#include "wbo_observation_model.h"

#include "cnpy.h"
#include "onnxruntime_cxx_api.h"
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <set>

namespace wbc_deploy
{
namespace
{

// NumPy may put ZIP64 sentinels in local headers even for tiny archives. The
// central directory carries usable sizes and offsets; cnpy's key loader does not.
cnpy::NpyArray loadNumericArray(const std::filesystem::path& path, const char* key)
{
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
  if (!file) throw std::runtime_error("Cannot open WBO model: " + path.string());
  uint16_t records = 0;
  size_t directory_size = 0, directory_offset = 0;
  cnpy::parse_zip_footer(file.get(), records, directory_size, directory_offset);
  auto read = [&](void* data, size_t size) {
    if (std::fread(data, 1, size, file.get()) != size) throw std::runtime_error("Truncated WBO NPZ");
  };
  auto u16 = [](const unsigned char* data) {
    return static_cast<uint16_t>(data[0] | static_cast<uint16_t>(data[1]) << 8);
  };
  auto u32 = [](const unsigned char* data) {
    return static_cast<uint32_t>(data[0]) | static_cast<uint32_t>(data[1]) << 8
      | static_cast<uint32_t>(data[2]) << 16 | static_cast<uint32_t>(data[3]) << 24;
  };
  std::fseek(file.get(), static_cast<long>(directory_offset), SEEK_SET);
  for (uint16_t i = 0; i < records; ++i) {
    std::array<unsigned char, 46> central{};
    read(central.data(), central.size());
    if (u32(central.data()) != 0x02014b50U) throw std::runtime_error("Invalid WBO ZIP directory");
    std::string name(u16(central.data() + 28), '\0');
    read(name.data(), name.size());
    std::fseek(file.get(), u16(central.data() + 30) + u16(central.data() + 32), SEEK_CUR);
    if (name != std::string(key) + ".npy") continue;
    const uint32_t compressed_size = u32(central.data() + 20), size = u32(central.data() + 24);
    if (size < 10 || size > 8 * 1024 * 1024 || compressed_size == 0
        || compressed_size > 8 * 1024 * 1024) throw std::runtime_error("Invalid WBO array size");
    std::fseek(file.get(), u32(central.data() + 42), SEEK_SET);
    std::array<unsigned char, 30> local{};
    read(local.data(), local.size());
    if (u32(local.data()) != 0x04034b50U) throw std::runtime_error("Invalid WBO ZIP entry");
    std::fseek(file.get(), u16(local.data() + 26) + u16(local.data() + 28), SEEK_CUR);
    std::vector<unsigned char> compressed(compressed_size), payload(size);
    read(compressed.data(), compressed.size());
    const auto method = u16(central.data() + 10);
    if (method == 0 && size == compressed_size) {
      payload = std::move(compressed);
    } else if (method == 8) {
      z_stream stream{};
      if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) throw std::runtime_error("Cannot inflate WBO array");
      stream.next_in = compressed.data();
      stream.avail_in = compressed.size();
      stream.next_out = payload.data();
      stream.avail_out = payload.size();
      const int result = inflate(&stream, Z_FINISH);
      inflateEnd(&stream);
      if (result != Z_STREAM_END || stream.total_out != size) throw std::runtime_error("Invalid compressed WBO array");
    } else {
      throw std::runtime_error("Unsupported WBO ZIP compression");
    }
    if (std::memcmp(payload.data(), "\x93NUMPY", 6) != 0 || payload[6] != 1) {
      throw std::runtime_error("WBO requires NPY version 1");
    }
    const size_t header_size = 10 + u16(payload.data() + 8);
    if (header_size > size) throw std::runtime_error("Truncated WBO NPY header");
    std::vector<size_t> shape;
    size_t word_size = 0;
    bool fortran = false;
    cnpy::parse_npy_header(payload.data(), word_size, shape, fortran);
    if ((word_size != 4 && word_size != 8) || shape.empty() || shape.size() > 2) {
      throw std::runtime_error("WBO coefficients require numeric vectors/matrices");
    }
    size_t elements = 1;
    for (const size_t dimension : shape) {
      if (dimension == 0 || dimension > (size - header_size) / word_size / elements) {
        throw std::runtime_error("Invalid WBO coefficient shape");
      }
      elements *= dimension;
    }
    if (elements * word_size != size - header_size) throw std::runtime_error("Truncated WBO coefficient data");
    cnpy::NpyArray array(shape, word_size, fortran);
    std::memcpy(array.data<char>(), payload.data() + header_size, array.num_bytes());
    return array;
  }
  throw std::runtime_error(std::string("Missing WBO array: ") + key);
}

Eigen::VectorXf loadVector(const std::filesystem::path& path, const char* key)
{
  const cnpy::NpyArray array = loadNumericArray(path, key);
  if (array.shape.size() != 1 || array.fortran_order) {
    throw std::runtime_error(std::string("WBO ") + key + " must be a vector");
  }
  Eigen::VectorXf result(array.shape[0]);
  if (array.word_size == sizeof(float)) {
    const float* values = array.data<float>();
    for (int i = 0; i < result.size(); ++i) result[i] = values[i];
  } else if (array.word_size == sizeof(double)) {
    const double* values = array.data<double>();
    for (int i = 0; i < result.size(); ++i) result[i] = static_cast<float>(values[i]);
  } else {
    throw std::runtime_error(std::string("Unsupported WBO dtype for ") + key);
  }
  if (!result.allFinite()) throw std::runtime_error(std::string("WBO nonfinite coefficients in ") + key);
  return result;
}

Eigen::MatrixXf loadMatrix(const std::filesystem::path& path, const char* key)
{
  const cnpy::NpyArray array = loadNumericArray(path, key);
  if (array.shape.size() != 2 || array.fortran_order) {
    throw std::runtime_error(std::string("WBO ") + key + " must be a matrix");
  }
  Eigen::MatrixXf result(array.shape[0], array.shape[1]);
  if (array.word_size == sizeof(float)) {
    const float* values = array.data<float>();
    for (int r = 0; r < result.rows(); ++r) {
      for (int c = 0; c < result.cols(); ++c) {
        result(r, c) = values[r * result.cols() + c];
      }
    }
  } else if (array.word_size == sizeof(double)) {
    const double* values = array.data<double>();
    for (int r = 0; r < result.rows(); ++r) {
      for (int c = 0; c < result.cols(); ++c) {
        result(r, c) = static_cast<float>(values[r * result.cols() + c]);
      }
    }
  } else {
    throw std::runtime_error(std::string("Unsupported WBO dtype for ") + key);
  }
  if (!result.allFinite()) throw std::runtime_error(std::string("WBO nonfinite coefficients in ") + key);
  return result;
}

Eigen::Matrix3f hat(const Eigen::Vector3f& value)
{
  Eigen::Matrix3f result;
  result << 0.0f, -value.z(), value.y(),
            value.z(), 0.0f, -value.x(),
            -value.y(), value.x(), 0.0f;
  return result;
}

Eigen::Matrix3f expMap(const Eigen::Vector3f& value)
{
  const float theta2 = value.squaredNorm();
  const float theta = std::sqrt(std::max(theta2, 1.0e-16f));
  const float a = theta2 < 1.0e-8f
    ? 1.0f - theta2 / 6.0f + theta2 * theta2 / 120.0f
    : std::sin(theta) / theta;
  const float b = theta2 < 1.0e-8f
    ? 0.5f - theta2 / 24.0f + theta2 * theta2 / 720.0f
    : (1.0f - std::cos(theta)) / std::max(theta2, 1.0e-16f);
  const Eigen::Matrix3f skew = hat(value);
  return Eigen::Matrix3f::Identity() + a * skew + b * skew * skew;
}

Eigen::Matrix3f so3Jacobian(const Eigen::Vector3f& value, float sign)
{
  const float theta2 = value.squaredNorm();
  const float theta = std::sqrt(std::max(theta2, 1.0e-16f));
  const float a = theta2 < 1.0e-8f
    ? 0.5f - theta2 / 24.0f + theta2 * theta2 / 720.0f
    : (1.0f - std::cos(theta)) / std::max(theta2, 1.0e-16f);
  const float b = theta2 < 1.0e-8f
    ? 1.0f / 6.0f - theta2 / 120.0f + theta2 * theta2 / 5040.0f
    : (theta - std::sin(theta)) / std::max(theta2 * theta, 1.0e-16f);
  const Eigen::Matrix3f skew = hat(value);
  return Eigen::Matrix3f::Identity() + sign * a * skew + b * skew * skew;
}

enum class OnnxMessage { Model, Graph, Node, Attribute, Tensor, SparseTensor, Training, Function };

// Traverse only ONNX protobuf fields which can contain tensors. This avoids a
// protobuf runtime dependency while rejecting external data in initializers,
// Constant attributes, nested graphs, sparse tensors, and local functions.
void requireSelfContainedOnnx(
  const unsigned char* cursor, const unsigned char* end,
  OnnxMessage kind = OnnxMessage::Model, unsigned depth = 0)
{
  if (depth > 64) throw std::runtime_error("NWBO-v4 ONNX nesting is too deep");
  const auto malformed = [] { throw std::runtime_error("NWBO-v4 malformed ONNX protobuf"); };
  const auto varint = [&]() {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      if (cursor == end) malformed();
      const uint8_t byte = *cursor++;
      if (shift == 63 && byte > 1) malformed();
      value |= uint64_t(byte & 127) << shift;
      if (!(byte & 128)) return value;
    }
    malformed();
    return uint64_t(0);
  };
  while (cursor < end) {
    const uint64_t tag = varint(), field = tag >> 3, wire = tag & 7;
    // Protobuf tags are uint32. ORT truncates oversized tags; accepting them
    // here could hide tensor-bearing fields from this integrity traversal.
    if (tag > 0xffffffffULL || field == 0) malformed();
    if (wire == 0) {
      const auto value = varint();
      if (kind == OnnxMessage::Tensor && field == 14 && value != 0) {
        throw std::runtime_error("NWBO-v4 requires a self-contained ONNX graph; external tensors are forbidden");
      }
      continue;
    }
    if (wire == 1 || wire == 5) {
      const size_t length = wire == 1 ? 8 : 4;
      if (static_cast<size_t>(end - cursor) < length) malformed();
      cursor += length;
      continue;
    }
    if (wire != 2) malformed();
    const auto length = varint();
    if (length > static_cast<uint64_t>(end - cursor)) malformed();
    const auto* child_end = cursor + length;
    bool nested = false;
    OnnxMessage child = OnnxMessage::Model;
    if (kind == OnnxMessage::Tensor && field == 13) {
      throw std::runtime_error("NWBO-v4 requires a self-contained ONNX graph; external tensors are forbidden");
    }
    const auto descend = [&](OnnxMessage message) { nested = true; child = message; };
    switch (kind) {
      case OnnxMessage::Model:
        if (field == 7) descend(OnnxMessage::Graph);
        else if (field == 20) descend(OnnxMessage::Training);
        else if (field == 25) descend(OnnxMessage::Function);
        break;
      case OnnxMessage::Graph:
        if (field == 1) descend(OnnxMessage::Node);
        else if (field == 5) descend(OnnxMessage::Tensor);
        else if (field == 15) descend(OnnxMessage::SparseTensor);
        break;
      case OnnxMessage::Node:
        if (field == 5) descend(OnnxMessage::Attribute);
        break;
      case OnnxMessage::Attribute:
        if (field == 5 || field == 10) descend(OnnxMessage::Tensor);
        else if (field == 6 || field == 11) descend(OnnxMessage::Graph);
        else if (field == 22 || field == 23) descend(OnnxMessage::SparseTensor);
        break;
      case OnnxMessage::SparseTensor:
        if (field == 1 || field == 2) descend(OnnxMessage::Tensor);
        break;
      case OnnxMessage::Training:
        if (field == 1 || field == 2) descend(OnnxMessage::Graph);
        break;
      case OnnxMessage::Function:
        if (field == 7) descend(OnnxMessage::Node);
        else if (field == 11) descend(OnnxMessage::Attribute);
        break;
      case OnnxMessage::Tensor: break;
    }
    if (nested) requireSelfContainedOnnx(cursor, child_end, child, depth + 1);
    cursor = child_end;
  }
}

}  // namespace

struct WboObservationModel::NeuralSession
{
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "nwbo_v4"};
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;

  const bool tracking;
  const char* velocity_input;
  const char* rotation_output;
  const char* velocity_output;

  NeuralSession(const std::filesystem::path& path, const std::vector<std::string>& names,
                NeuralWboContract contract)
  : tracking(contract == NeuralWboContract::SuperMimicTracking),
    velocity_input(tracking ? "qd" : "qdot"),
    rotation_output(tracking ? "rotation_matrices" : "rotation_bf"),
    velocity_output(tracking ? "relative_angular_velocity" : "omega_relative_b")
  {
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
    // The graph must be a single-file artifact bound by its manifest hash.
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = stream.tellg();
    if (!stream || size <= 0 || size > 256 * 1024 * 1024) {
      throw std::runtime_error("NWBO-v4 cannot read ONNX model: " + path.string());
    }
    std::vector<char> bytes(static_cast<size_t>(size));
    stream.seekg(0);
    if (!stream.read(bytes.data(), bytes.size())) {
      throw std::runtime_error("NWBO-v4 truncated ONNX model: " + path.string());
    }
    const auto* first = reinterpret_cast<const unsigned char*>(bytes.data());
    requireSelfContainedOnnx(first, first + bytes.size());
    session = std::make_unique<Ort::Session>(env, bytes.data(), bytes.size(), options);
    const auto metadata = session->GetModelMetadata();
    Ort::AllocatorWithDefaultOptions allocator;
    const auto property = [&](const char* key) {
      auto value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
      if (!value) throw std::runtime_error(std::string("NWBO-v4 missing ONNX metadata: ") + key);
      return std::string(value.get());
    };
    const auto require_property = [&](const char* key, const char* expected) {
      if (property(key) != expected) {
        throw std::runtime_error(std::string("NWBO-v4 incompatible ONNX metadata: ") + key);
      }
    };
    if (!tracking) {
      require_property("model_family", "nwbo_v4");
      require_property("source_sha256", "41eb30bc8e29807ca4f37b3a889038a868d367c3101a5e1951a9cf9d6eab3f02");
      require_property("so3_jacobian", "left");
      require_property("input_coordinates", "absolute_radians");
      require_property("rotation_frame", "pelvis_from_wbo");
      require_property("omega_frame", "pelvis");
    }
    const std::vector<std::string> canonical = {
      "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
      "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
      "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
      "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
      "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
      "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
      "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
      "right_wrist_yaw_joint"};
    if (names != canonical || (!tracking && YAML::Load(property("joint_names")).as<std::vector<std::string>>() != canonical)) {
      throw std::runtime_error("NWBO-v4 model joint order must match canonical 29-joint metadata");
    }
    if (session->GetInputCount() != 2 || session->GetOutputCount() != 2) {
      throw std::runtime_error("NWBO-v4 ONNX requires two inputs and two outputs");
    }
    for (const bool input : {true, false}) {
      std::set<std::string> seen;
      for (size_t index = 0; index < 2; ++index) {
        const std::string name = input ? session->GetInputNameAllocated(index, allocator).get()
                                       : session->GetOutputNameAllocated(index, allocator).get();
        const auto type = input ? session->GetInputTypeInfo(index) : session->GetOutputTypeInfo(index);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        const bool valid_name = input ? (name == "q" || name == velocity_input)
                                      : (name == rotation_output || name == velocity_output);
        const auto expected = input ? std::vector<int64_t>{-1, 29}
          : (name == rotation_output ? std::vector<int64_t>{-1, 3, 3} : std::vector<int64_t>{-1, 3});
        if (!valid_name || !seen.insert(name).second
            || tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
            || tensor.GetShape() != expected) {
          throw std::runtime_error("NWBO-v4 ONNX requires float32 batch/29 inputs and rotation/omega outputs: " + name);
        }
      }
    }
  }

  std::pair<Eigen::Matrix3f, Eigen::Vector3f> evaluate(
    Eigen::VectorXf& q, Eigen::VectorXf& qdot) const
  {
    const std::array<int64_t, 2> shape{1, 29};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<Ort::Value, 2> inputs{
      Ort::Value::CreateTensor<float>(memory, q.data(), 29, shape.data(), shape.size()),
      Ort::Value::CreateTensor<float>(memory, qdot.data(), 29, shape.data(), shape.size())};
    const std::array<const char*, 2> input_names{"q", velocity_input};
    const std::array<const char*, 2> output_names{rotation_output, velocity_output};
    auto outputs = session->Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(),
                                inputs.size(), output_names.data(), output_names.size());
    if (!outputs[0].IsTensor() || !outputs[1].IsTensor()
        || outputs[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, 3, 3}
        || outputs[1].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1, 3}) {
      throw std::runtime_error("NWBO-v4 ONNX produced invalid runtime shape");
    }
    using RowMajor3 = Eigen::Matrix<float, 3, 3, Eigen::RowMajor>;
    const Eigen::Matrix3f rotation = Eigen::Map<const RowMajor3>(outputs[0].GetTensorData<float>());
    const Eigen::Vector3f omega = Eigen::Map<const Eigen::Vector3f>(outputs[1].GetTensorData<float>());
    if (!rotation.allFinite() || !omega.allFinite()
        || (rotation.transpose() * rotation - Eigen::Matrix3f::Identity()).cwiseAbs().maxCoeff() > 5.e-4f
        || std::abs(rotation.determinant() - 1.f) > 5.e-4f) {
      throw std::runtime_error("NWBO-v4 ONNX produced invalid rotation or angular velocity");
    }
    return {rotation, omega};
  }
};

WboObservationModel::WboObservationModel(
  const std::filesystem::path& path,
  const std::vector<std::string>& policy_joint_names,
  const std::vector<std::string>& model_joint_names,
  NeuralWboContract contract)
: policy_joint_count_(policy_joint_names.size())
{
  if (policy_joint_count_ != 29) throw std::runtime_error("NWBO-v4 policy requires exactly 29 joints");
  std::unordered_map<std::string, int> policy_index;
  for (size_t index = 0; index < policy_joint_names.size(); ++index) {
    if (!policy_index.emplace(policy_joint_names[index], index).second) {
      throw std::runtime_error("NWBO-v4 policy contains duplicate joint names");
    }
  }
  for (const auto& name : model_joint_names) {
    const auto found = policy_index.find(name);
    if (found == policy_index.end()) throw std::runtime_error("NWBO-v4 joint missing from policy: " + name);
    joint_indices_.push_back(found->second);
  }
  neural_ = std::make_shared<NeuralSession>(path, model_joint_names, contract);
}

WboObservationModel::WboObservationModel(
  const std::filesystem::path& model_path,
  const std::vector<std::string>& policy_joint_names,
  const std::vector<std::string>& model_joint_names,
  int polynomial_degree,
  const std::string& so3_jacobian,
  const std::string& coefficient_key)
: degree_(polynomial_degree),
  jacobian_sign_(so3_jacobian == "left" ? 1.0f : -1.0f),
  theta_(loadMatrix(model_path, coefficient_key.c_str())),
  q_mean_(loadVector(model_path, "q_mean")),
  q_scale_(loadVector(model_path, "q_scale"))
{
  if (degree_ != 2 && degree_ != 3) {
    throw std::runtime_error("WBO polynomial degree must be 2 or 3");
  }
  if (so3_jacobian != "left" && so3_jacobian != "right") {
    throw std::runtime_error("WBO SO(3) Jacobian must be left or right");
  }
  if (q_mean_.size() != static_cast<int>(model_joint_names.size())
      || q_scale_.size() != q_mean_.size()) {
    throw std::runtime_error("WBO model joint metadata size mismatch");
  }

  std::unordered_map<std::string, int> policy_index;
  for (int i = 0; i < static_cast<int>(policy_joint_names.size()); ++i) {
    if (!policy_index.emplace(policy_joint_names[i], i).second) {
      throw std::runtime_error("WBO policy contains duplicate joint names");
    }
  }
  for (const auto& name : model_joint_names) {
    const auto it = policy_index.find(name);
    if (it == policy_index.end()) {
      throw std::runtime_error("WBO joint missing from policy: " + name);
    }
    joint_indices_.push_back(it->second);
  }

  monomials_.push_back({});
  std::vector<int> current;
  std::function<void(int, int)> append_order = [&](int start, int remaining) {
    if (remaining == 0) {
      monomials_.push_back(current);
      return;
    }
    for (int i = start; i < q_mean_.size(); ++i) {
      current.push_back(i);
      append_order(i, remaining - 1);
      current.pop_back();
    }
  };
  for (int order = 1; order <= degree_; ++order) append_order(0, order);

  if (theta_.rows() != 3 || theta_.cols() != static_cast<int>(monomials_.size())) {
    throw std::runtime_error("WBO Theta shape does not match polynomial basis");
  }
  if ((q_scale_.array() <= 1.0e-12f).any()) {
    throw std::runtime_error("WBO q_scale must be positive");
  }
}

Eigen::VectorXf WboObservationModel::features(const Eigen::VectorXf& z) const
{
  Eigen::VectorXf result(monomials_.size());
  for (int i = 0; i < result.size(); ++i) {
    float value = 1.0f;
    for (const int index : monomials_[i]) value *= z[index];
    result[i] = value;
  }
  return result;
}

Eigen::VectorXf WboObservationModel::featureRates(
  const Eigen::VectorXf& z, const Eigen::VectorXf& zdot) const
{
  Eigen::VectorXf result = Eigen::VectorXf::Zero(monomials_.size());
  for (int i = 1; i < result.size(); ++i) {
    const auto& term = monomials_[i];
    for (int differentiated = 0; differentiated < static_cast<int>(term.size()); ++differentiated) {
      float value = zdot[term[differentiated]];
      for (int position = 0; position < static_cast<int>(term.size()); ++position) {
        if (position != differentiated) value *= z[term[position]];
      }
      result[i] += value;
    }
  }
  return result;
}

WboObservation WboObservationModel::evaluate(
  const Eigen::VectorXf& joint_position,
  const Eigen::VectorXf& joint_velocity,
  const Eigen::Quaternionf& base_quaternion_world,
  const Eigen::Vector3f& base_angular_velocity_body,
  const Eigen::Vector3f& gravity_world) const
{
  if (joint_position.size() != joint_velocity.size()) {
    throw std::runtime_error("WBO joint position/velocity size mismatch");
  }
  if (!joint_position.allFinite() || !joint_velocity.allFinite()
      || !base_quaternion_world.coeffs().allFinite() || base_quaternion_world.norm() < 1.0e-6f
      || !base_angular_velocity_body.allFinite() || !gravity_world.allFinite()) {
    throw std::runtime_error("WBO observation input contains invalid sensor data");
  }
  if (neural_ && joint_position.size() != static_cast<int>(policy_joint_count_)) {
    throw std::runtime_error("NWBO-v4 policy joint vector must contain exactly 29 values");
  }
  Eigen::VectorXf q(joint_indices_.size());
  Eigen::VectorXf qdot(joint_indices_.size());
  for (int i = 0; i < static_cast<int>(joint_indices_.size()); ++i) {
    const int source = joint_indices_[i];
    if (source >= joint_position.size()) {
      throw std::runtime_error("WBO policy joint vector is too short");
    }
    q[i] = joint_position[source];
    qdot[i] = joint_velocity[source];
  }

  Eigen::Matrix3f relative_rotation;
  Eigen::Vector3f relative_omega;
  if (neural_) {
    const auto value = neural_->evaluate(q, qdot);
    relative_rotation = value.first;
    relative_omega = value.second;
  } else {
    const Eigen::VectorXf z = (q - q_mean_).cwiseQuotient(q_scale_);
    const Eigen::VectorXf zdot = qdot.cwiseQuotient(q_scale_);
    const Eigen::Vector3f rotation_vector = theta_ * features(z);
    const Eigen::Vector3f rotation_vector_rate = theta_ * featureRates(z, zdot);
    relative_rotation = expMap(rotation_vector);
    relative_omega = so3Jacobian(rotation_vector, jacobian_sign_) * rotation_vector_rate;
  }
  const Eigen::Matrix3f base_rotation = base_quaternion_world.normalized().toRotationMatrix();

  WboObservation result;
  result.rotation_w = base_rotation * relative_rotation;
  result.angular_velocity_b = base_angular_velocity_body + relative_omega;
  result.projected_gravity =
    result.rotation_w.transpose() * gravity_world;
  if (!result.rotation_w.allFinite() || !result.angular_velocity_b.allFinite()
      || !result.projected_gravity.allFinite()) {
    throw std::runtime_error("WBO observation evaluation produced nonfinite output");
  }
  return result;
}

}  // namespace wbc_deploy
