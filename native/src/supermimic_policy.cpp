#include "supermimic_policy.h"

#include "WbcMotionLoader.h"
#include "bundle_integrity.h"
#include "cnpy.h"
#include "motion_npz.h"
#include "onnxruntime_cxx_api.h"
#include "wbo_observation_model.h"
#include "wbo_observation_runtime.h"
#include "ddc_observation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <zlib.h>

namespace wbc_deploy
{
namespace
{

constexpr size_t kJoints = 29;
constexpr size_t kObs = 99;
constexpr size_t kHistory = 10;
constexpr size_t kGoal = 730;

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error("SuperMimic: " + message);
}

template<typename T>
T integerAt(const unsigned char* bytes)
{
  T value{};
  for (size_t i = 0; i < sizeof(T); ++i) value |= static_cast<T>(bytes[i]) << (8 * i);
  return value;
}

void readExact(FILE* file, void* output, size_t bytes)
{
  require(std::fread(output, 1, bytes, file) == bytes, "truncated WBO NPZ");
}

// cnpy counts Unicode characters as bytes. Read the small metadata entries with
// their NPY descriptor intact, then convert UTF-32 G1 identifiers to ASCII.
struct NpyMember
{
  cnpy::NpyArray array;
  std::string dtype;
};

NpyMember readWboMember(const std::filesystem::path& path, const std::string& key)
{
  std::unique_ptr<FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "rb"), &std::fclose);
  require(file != nullptr, "cannot open WBO model");
  uint16_t records = 0;
  size_t directory_bytes = 0, directory_offset = 0;
  cnpy::parse_zip_footer(file.get(), records, directory_bytes, directory_offset);
  require(std::fseek(file.get(), static_cast<long>(directory_offset), SEEK_SET) == 0,
          "cannot seek WBO NPZ directory");
  for (uint16_t record = 0; record < records; ++record) {
    std::array<unsigned char, 46> central{};
    readExact(file.get(), central.data(), central.size());
    require(integerAt<uint32_t>(central.data()) == 0x02014b50U, "invalid WBO ZIP directory");
    const auto name_size = integerAt<uint16_t>(central.data() + 28);
    const auto extra_size = integerAt<uint16_t>(central.data() + 30);
    const auto comment_size = integerAt<uint16_t>(central.data() + 32);
    std::string name(name_size, '\0');
    readExact(file.get(), name.data(), name.size());
    require(std::fseek(file.get(), extra_size + comment_size, SEEK_CUR) == 0,
            "invalid WBO ZIP metadata");
    if (name != key + ".npy") continue;

    const auto method = integerAt<uint16_t>(central.data() + 10);
    const auto compressed_size = integerAt<uint32_t>(central.data() + 20);
    const auto size = integerAt<uint32_t>(central.data() + 24);
    require(size >= 10 && size <= 8 * 1024 * 1024 && compressed_size > 0
            && compressed_size <= 8 * 1024 * 1024, "invalid WBO metadata size");
    require((integerAt<uint16_t>(central.data() + 8) & 1) == 0,
            "encrypted WBO arrays are unsupported");
    const auto offset = integerAt<uint32_t>(central.data() + 42);
    require(std::fseek(file.get(), offset, SEEK_SET) == 0, "invalid WBO array offset");
    std::array<unsigned char, 30> local{};
    readExact(file.get(), local.data(), local.size());
    require(integerAt<uint32_t>(local.data()) == 0x04034b50U, "invalid WBO ZIP entry");
    require(std::fseek(file.get(), integerAt<uint16_t>(local.data() + 26)
                     + integerAt<uint16_t>(local.data() + 28), SEEK_CUR) == 0,
            "invalid WBO ZIP entry header");
    std::vector<unsigned char> compressed(compressed_size), payload(size);
    readExact(file.get(), compressed.data(), compressed.size());
    if (method == 0) {
      require(compressed_size == size, "invalid stored WBO array");
      payload = std::move(compressed);
    } else {
      require(method == 8, "unsupported WBO ZIP compression");
      z_stream stream{};
      require(inflateInit2(&stream, -MAX_WBITS) == Z_OK, "cannot inflate WBO metadata");
      stream.next_in = compressed.data();
      stream.avail_in = compressed.size();
      stream.next_out = payload.data();
      stream.avail_out = payload.size();
      const int result = inflate(&stream, Z_FINISH);
      inflateEnd(&stream);
      require(result == Z_STREAM_END && stream.total_out == size, "invalid compressed WBO array");
    }
    require(std::memcmp(payload.data(), "\x93NUMPY", 6) == 0 && payload[6] == 1,
            "WBO metadata requires NPY version 1");
    const size_t header_size = 10 + integerAt<uint16_t>(payload.data() + 8);
    require(header_size <= payload.size(), "truncated WBO NPY header");
    const std::string header(reinterpret_cast<const char*>(payload.data() + 10), header_size - 10);
    static const std::regex descriptor("['\"]descr['\"]\\s*:\\s*['\"]([<|][A-Za-z][0-9]+)['\"]");
    std::smatch match;
    require(std::regex_search(header, match, descriptor), "unsupported WBO NPY descriptor");
    const std::string dtype = match[1];
    require(dtype[1] != 'O', "pickled WBO metadata is not allowed");
    size_t word_size = 0;
    std::vector<size_t> shape;
    bool fortran = false;
    cnpy::parse_npy_header(payload.data(), word_size, shape, fortran);
    require(!fortran && word_size > 0, "WBO arrays must be C-contiguous");
    if (dtype[1] == 'U') word_size *= 4;
    require(word_size <= size, "invalid WBO dtype width");
    size_t elements = 1;
    for (const size_t dimension : shape) {
      require(dimension > 0 && dimension <= size / word_size / elements,
              "invalid WBO array shape");
      elements *= dimension;
    }
    require(elements <= (size - header_size) / word_size
            && elements * word_size == size - header_size, "WBO NPY payload size mismatch");
    cnpy::NpyArray array(shape, word_size, false);
    std::memcpy(array.data<char>(), payload.data() + header_size, array.num_bytes());
    return {std::move(array), dtype};
  }
  throw std::runtime_error("SuperMimic: missing WBO array " + key);
}

std::vector<std::string> strings(const NpyMember& member)
{
  const bool unicode = member.dtype[1] == 'U';
  require(unicode || member.dtype[1] == 'S', "WBO identifiers must be byte or Unicode strings");
  const auto& array = member.array;
  const size_t width = array.word_size / (unicode ? 4 : 1);
  std::vector<std::string> result;
  for (size_t i = 0; i < array.num_vals; ++i) {
    std::string value;
    bool ended = false;
    for (size_t j = 0; j < width; ++j) {
      const auto* bytes = array.data<unsigned char>() + i * array.word_size;
      const uint32_t code = unicode ? integerAt<uint32_t>(bytes + 4 * j) : bytes[j];
      require(code <= 127 && !(ended && code != 0), "invalid ASCII WBO identifier");
      if (code == 0) ended = true;
      else value.push_back(static_cast<char>(code));
    }
    require(!value.empty(), "empty WBO identifier");
    result.push_back(std::move(value));
  }
  return result;
}

std::unique_ptr<WboObservationModel> loadWbo(
  const std::filesystem::path& path, const std::vector<std::string>& policy_names,
  const std::string& coefficient = "theta")
{
  const auto names_array = readWboMember(path, "joint_names");
  require(names_array.array.shape.size() == 1, "WBO joint_names must be a vector");
  const auto names = strings(names_array);
  require(std::set<std::string>(names.begin(), names.end()).size() == names.size(),
          "duplicate WBO joint names");
  const auto degree = readWboMember(path, "poly_degree");
  require(degree.dtype == "<i8" && degree.array.num_vals == 1, "WBO degree must be int64");
  const int64_t order = degree.array.data<int64_t>()[0];
  require(order == 2 || order == 3, "WBO polynomial degree must be 2 or 3");
  const auto jacobian = readWboMember(path, "so3_jacobian");
  require(jacobian.array.num_vals == 1 && strings(jacobian).front() == "left",
          "WBO requires the left SO(3) Jacobian");
  for (const char* key : {coefficient.c_str(), "q_mean", "q_scale"}) {
    const auto member = readWboMember(path, key);
    require(member.dtype == "<f4" || member.dtype == "<f8", std::string("WBO ") + key + " must be floating point");
  }
  return std::make_unique<WboObservationModel>(path, policy_names, names, order, "left", coefficient);
}

std::vector<float> metadataVector(const YAML::Node& config, const char* key)
{
  const auto values = config[key].as<std::vector<float>>();
  require(values.size() == kJoints && std::all_of(values.begin(), values.end(),
          [](float value) { return std::isfinite(value); }), std::string("invalid metadata ") + key);
  return values;
}

YAML::Node validateBundle(const std::filesystem::path& root, const std::string& family)
{
  require(family == "supermimic" || family == "instanttrack" || family == "ddc"
          || family == "supermimic_tracking", "unsupported policy family");
  const auto manifest = YAML::LoadFile((root / "bundle_manifest.json").string());
  require(manifest["schema"].as<std::string>() == family + "_deploy_bundle_v1", "invalid bundle schema/family");
  const auto config = YAML::LoadFile((root / "params/config.json").string());
  const auto wbo_family = config["wbo_model_family"].as<std::string>("polynomial");
  require(wbo_family == "polynomial" || wbo_family == "legacy_polynomial" || wbo_family == "nwbo_v4"
          || wbo_family == "tracking_neural", "unsupported WBO model family");
  const bool tracking = family == "supermimic_tracking";
  require(tracking == (wbo_family == "tracking_neural"), "incompatible tracking WBO contract");
  const bool neural_wbo = wbo_family == "nwbo_v4";
  if (neural_wbo) {
    require(family == "ddc", "NWBO-v4 requires a DDC policy bundle");
    require(config["wbo_training_status"] && config["wbo_training_status"].as<std::string>() == "trained",
            "NWBO-v4 formal bundle requires trained WBO training status");
    require(config["nwbo_v4_policy_updates"] && config["nwbo_v4_policy_updates"].as<int64_t>(0) > 0,
            "NWBO-v4 formal bundle requires positive v4 policy updates");
    require(!config["initialized_only"] || !config["initialized_only"].as<bool>(),
            "NWBO-v4 formal bundle refuses initialized_only actors");
  }
  std::vector<std::string> required_files = {
    "params/config.json", "params/policy.onnx", "params/export_report.json"};
  if (neural_wbo) required_files.insert(required_files.end(), {"params/wbo_v4.onnx", "params/wbo_model.pt"});
  else required_files.push_back(tracking ? "params/wbo_evaluation.onnx" : "params/wbo_model.npz");
  for (const auto& relative : required_files) {
    const auto entry = manifest["files"][relative];
    require(entry.IsMap(), std::string("missing bundle manifest entry ") + relative);
    const std::string expected = entry["sha256"].as<std::string>();
    require(expected.size() == 64 && std::all_of(expected.begin(), expected.end(),
            [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); }), "invalid SHA256");
    const auto path = root / relative;
    require(!std::filesystem::is_symlink(path) && std::filesystem::is_regular_file(path), std::string("missing or nonlocal bundle file ") + relative);
    require(!entry["size"] || entry["size"].as<uintmax_t>() == std::filesystem::file_size(path),
            std::string("bundle size changed: ") + relative);
    require(sha256File(path) == expected, std::string("bundle SHA256 changed: ") + relative);
  }
  if (family == "ddc") {
    const auto entry = manifest["files"]["params/fk.json"];
    require(entry && entry["sha256"].as<std::string>() == sha256File(root / "params/fk.json"), "DDC FK checksum mismatch");
    require(config["policy_family"].as<std::string>() == "ddc"
      && config["obs_dim"].as<int>() == 123 && config["goal_dim"].as<int>() == 363
      && config["history_length"].as<int>() == 1 && config["goal_frames"].as<int>() == 5
      && config["task"].as<std::string>() == "ddc_mbrl_wbo_heading"
      && config["terminal_recovery"]["enabled"].as<bool>()
      && config["imu_body"].as<std::string>() == "pelvis"
      && config["quaternion_order"].as<std::string>() == "wxyz"
      && config["gyro_frame"].as<std::string>() == "pelvis"
      && config["wbo_omega_frame"].as<std::string>() == "pelvis"
      && config["training_wbo_sha256"].as<std::string>()
        == config[neural_wbo ? "wbo_source_sha256" : "wbo_model_sha256"].as<std::string>()
      && !config["observation_noise"].as<bool>()
      && std::abs(config["control_dt"].as<float>()-.02f)<1.e-6f,"incompatible DDC source/recovery contract");
  }
  if (family == "instanttrack") {
    require(config["policy_family"].as<std::string>() == family
            && config["robot"].as<std::string>() == "g1_wbo"
            && config["imu_body"].as<std::string>() == "pelvis"
            && config["quaternion_order"].as<std::string>() == "wxyz"
            && config["gyro_frame"].as<std::string>() == "pelvis"
            && config["wbo_omega_frame"].as<std::string>() == "pelvis"
            && config["history_order"].as<std::string>() == "oldest_to_newest"
            && !config["observation_noise"].as<bool>()
            && std::abs(config["control_dt"].as<float>() - 0.02f) < 1.0e-6f
            && config["action_clip"].as<float>() == 20.f
            && std::isfinite(config["ref_residual"].as<float>()),
            "incompatible InstantTrack observation/action contract");
  }
  if (tracking) {
    require(config["policy_family"].as<std::string>() == family
      && config["obs_dim"].as<int>() == 93 && config["goal_dim"].as<int>() == 640
      && config["history_length"].as<int>() == 1 && config["goal_frames"].as<int>() == 10
      && config["goal_frame_stride"].as<int>() == 5
      && config["task"].as<std::string>() == "motion"
      && config["imu_body"].as<std::string>() == "pelvis"
      && config["quaternion_order"].as<std::string>() == "wxyz"
      && config["gyro_frame"].as<std::string>() == "pelvis"
      && std::abs(config["control_dt"].as<float>() - .02f) < 1.e-6f,
      "incompatible full-corpus tracking contract");
  }
  require(family == "ddc" || tracking || (config["obs_dim"].as<int>() == kObs
          && config["history_length"].as<int>() == kHistory
          && config["goal_frames"].as<int>() == 10
          && config["task"].as<std::string>() == "wbo"), "incompatible checkpoint dimensions/task");
  require(config["policy_sha256"].as<std::string>()
            == manifest["files"]["params/policy.onnx"]["sha256"].as<std::string>(), "policy metadata SHA256 mismatch");
  const std::string wbo_filename = tracking ? "wbo_evaluation.onnx"
    : (neural_wbo ? "wbo_v4.onnx" : "wbo_model.npz");
  require(config["wbo_model_file"].as<std::string>() == wbo_filename
          && config["wbo_model_sha256"].as<std::string>()
            == manifest["files"]["params/" + wbo_filename]["sha256"].as<std::string>(), "WBO metadata SHA256 mismatch");
  if (neural_wbo) {
    require(config["wbo_source_file"].as<std::string>() == "wbo_model.pt"
            && config["wbo_source_sha256"].as<std::string>()
              == manifest["files"]["params/wbo_model.pt"]["sha256"].as<std::string>(),
            "WBO source metadata SHA256 mismatch");
  }
  const auto report = YAML::LoadFile((root / "params/export_report.json").string());
  require(report["passed"].as<bool>(false), "ONNX export parity report did not pass");
  require(report["policy_sha256"].as<std::string>() == config["policy_sha256"].as<std::string>(),
          "ONNX parity report refers to a different policy");
  if (neural_wbo) {
    for (const auto* key : {"wbo_model_family", "wbo_model_sha256", "wbo_source_sha256"}) {
      require(report[key] && report[key].as<std::string>() == config[key].as<std::string>(),
              std::string("ONNX parity report refers to a different WBO: ") + key);
    }
  }
  if (tracking) {
    require(report["wbo_model_sha256"].as<std::string>() == config["wbo_model_sha256"].as<std::string>()
      && report["actor_checkpoint_sha256"].as<std::string>() == config["actor_checkpoint_sha256"].as<std::string>()
      && report["frames"].as<int>() >= 200,
      "tracking parity report refers to a different model or inadequate fixture");
  }
  validate_g1_joint_order(config["joint_names"].as<std::vector<std::string>>());
  return config;
}

std::unique_ptr<WboObservationModel> loadBundleWbo(
  const std::filesystem::path& root, const YAML::Node& metadata, const std::string& family)
{
  if (family == "supermimic_tracking") {
    return std::make_unique<WboObservationModel>(root / "params/wbo_evaluation.onnx",
      metadata["joint_names"].as<std::vector<std::string>>(),
      metadata["wbo_joint_names"].as<std::vector<std::string>>(), NeuralWboContract::SuperMimicTracking);
  }
  if (metadata["wbo_model_family"].as<std::string>("polynomial") == "nwbo_v4") {
    return loadNeuralWboObservationModel(metadata, root / "params");
  }
  return loadWbo(root / "params/wbo_model.npz",
    metadata["joint_names"].as<std::vector<std::string>>(), family == "ddc" ? "Theta" : "theta");
}

void append(std::vector<float>& output, const Eigen::VectorXf& value)
{
  output.insert(output.end(), value.data(), value.data() + value.size());
}

void appendRotation(std::vector<float>& output, const Eigen::Matrix3f& rotation)
{
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 2; ++column) output.push_back(rotation(row, column));
  }
}

void validateMotion(const WbcMotionLoader& motion)
{
  require(motion.num_frames > 0 && std::isfinite(motion.dt)
          && std::abs(motion.dt - 0.02f) <= 1.0e-6f, "motion must have native 50 Hz samples");
}

WboObservation referenceWbo(const WboObservationModel& wbo, const MotionReferenceFrame& frame)
{
  require(frame.joint_position.size() == kJoints && frame.joint_velocity.size() == kJoints,
          "reference requires 29 canonical joints");
  const Eigen::Quaternionf pelvis = frame.quaternion.normalized();
  auto result = wbo.evaluate(frame.joint_position, frame.joint_velocity, pelvis,
                            pelvis.conjugate() * frame.angular_velocity);
  // WBOMDP stores references as quaternions, then converts back to matrices.
  result.rotation_w = Eigen::Quaternionf(result.rotation_w).normalized().toRotationMatrix();
  return result;
}

}  // namespace

struct SuperMimicPolicy::Impl
{
  explicit Impl(const std::filesystem::path& root, const std::string& family)
  : root_directory(root),metadata(validateBundle(root, family)), tracking(family == "supermimic_tracking"),
    default_q(metadataVector(metadata, "default_joint_pos")),
    action_scale(metadataVector(metadata, "action_scale")),
    wbo(loadBundleWbo(root, metadata, family)),
    env(ORT_LOGGING_LEVEL_WARNING, "supermimic")
  {
    if (family == "ddc") {
      ddc = std::make_unique<DdcObservation>(YAML::LoadFile((root / "params/fk.json").string()));
    }
    if (ddc || tracking) {
      const auto files = YAML::LoadFile((root / "bundle_manifest.json").string())["files"];
      for (const auto& entry : files) {
        const std::filesystem::path name(entry.first.as<std::string>());
        if (name.parent_path() == "motions" && name.extension() == ".npz") {
          const auto hash = entry.second["sha256"].as<std::string>();
          require(hash.size() == 64, "invalid prepared DDC reference hash");
          reference_hashes.insert(hash);
        }
      }
      require(!reference_hashes.empty(), "missing prepared reference hashes");
    }
    const auto stiffness = metadataVector(metadata, "stiffness");
    const auto damping = metadataVector(metadata, "damping");
    for (size_t i = 0; i < kJoints; ++i) {
      require(action_scale[i] > 0 && stiffness[i] > 0 && damping[i] >= 0, "invalid action scale or PD gains");
    }
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
    session = std::make_unique<Ort::Session>(env, (root / "params/policy.onnx").c_str(), options);
    require(session->GetInputCount() == 2 && session->GetOutputCount() == 1, "ONNX requires two inputs and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    std::set<std::string> seen;
    for (size_t i = 0; i < session->GetInputCount(); ++i) {
      const std::string name = session->GetInputNameAllocated(i, allocator).get();
      const auto obs_name = tracking ? "history" : (ddc ? "obs" : "obs_history");
      require(seen.insert(name).second && (name == obs_name || name == "goal"), "invalid ONNX input name");
      const auto type = session->GetInputTypeInfo(i);
      const auto tensor = type.GetTensorTypeAndShapeInfo();
      const auto expected = tracking
        ? (name == "history" ? std::vector<int64_t>{-1,1,93} : std::vector<int64_t>{-1,640})
        : (ddc ? (name == "obs" ? std::vector<int64_t>{1,123} : std::vector<int64_t>{1,363})
                               : (name == "obs_history" ? std::vector<int64_t>{1,10,99} : std::vector<int64_t>{1,730}));
      require(tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
              && tensor.GetShape() == expected, "ONNX input must be float32 with fixed checkpoint shape: " + name);
    }
    const std::string output_name = session->GetOutputNameAllocated(0, allocator).get();
    const auto output_type = session->GetOutputTypeInfo(0);
    const auto output_tensor = output_type.GetTensorTypeAndShapeInfo();
    require(output_name == "actions" && output_tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
            && output_tensor.GetShape() == std::vector<int64_t>{tracking ? -1 : 1, 29}, "invalid ONNX actions shape");
    action.assign(kJoints, 0.0f);
  }

  std::filesystem::path root_directory;
  YAML::Node metadata;
  const bool tracking;
  std::vector<float> default_q, action_scale;
  std::unique_ptr<WboObservationModel> wbo;
  std::unique_ptr<DdcObservation> ddc;
  Ort::Env env;
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;
  std::vector<float> history, action, last_goal;

  std::vector<float> observation(const isaaclab::ArticulationData& data,
                                 const WbcMotionLoader& motion, Eigen::Matrix3f* rotation) const;

  struct ReferenceRotation {
    bool valid = false;
    Eigen::Matrix<float, kJoints, 1> q, dq;
    Eigen::Quaternionf pelvis;
    Eigen::Matrix3f rotation;
  };
  // The ten samples span 45 policy frames, including synthetic negative entry frames.
  std::array<ReferenceRotation, 64> tracking_rotations;

  std::vector<float> trackingGoal(const WbcMotionLoader& motion, const Eigen::Matrix3f& rotation)
  {
    std::vector<float> output, orientations;
    output.reserve(640);
    orientations.reserve(60);
    for (int offset = 0; offset < 50; offset += 5) {
      const auto ref = motion.trackingGoalFrame(offset);
      append(output, ref.joint_position);
      append(output, ref.joint_velocity);
      // Training compares the desired whole-body frame to the measured whole-body frame.
      const auto slot = static_cast<size_t>(motion.trackingGoalIndex(offset)) % tracking_rotations.size();
      auto& cached = tracking_rotations[slot];
      // Comparing the exact inference inputs also handles a new clip, heading reset,
      // a rebuilt approach or a terminal hold at a previously sampled frame.
      if (!cached.valid || cached.pelvis.coeffs() != ref.quaternion.coeffs()
          || cached.q != ref.joint_position || cached.dq != ref.joint_velocity) {
        cached.rotation = wbo->evaluate(ref.joint_position, ref.joint_velocity, ref.quaternion,
                                        Eigen::Vector3f::Zero()).rotation_w;
        cached.q = ref.joint_position;
        cached.dq = ref.joint_velocity;
        cached.pelvis = ref.quaternion;
        cached.valid = true;
      }
      appendRotation(orientations, rotation.transpose() * cached.rotation);
    }
    output.insert(output.end(), orientations.begin(), orientations.end());
    return output;
  }
  std::set<std::string> reference_hashes;
  Eigen::Quaternionf heading_alignment=Eigen::Quaternionf::Identity();
};

SuperMimicPolicy::SuperMimicPolicy(const std::filesystem::path& policy_dir, const std::string& family)
: impl_(std::make_unique<Impl>(policy_dir, family))
{}

SuperMimicPolicy::~SuperMimicPolicy() = default;

YAML::Node SuperMimicPolicy::deploymentConfig() const
{
  YAML::Node config;
  config["step_dt"] = 0.02f;
  for (size_t i = 0; i < kJoints; ++i) config["joint_ids_map"].push_back(static_cast<int>(i));
  for (const char* key : {"default_joint_pos", "stiffness", "damping"}) {
    config[key] = YAML::Clone(impl_->metadata[key]);
  }
  auto action = config["actions"]["JointPositionAction"];
  action["joint_ids"] = YAML::Node(YAML::NodeType::Null);
  action["scale"] = impl_->action_scale;
  action["offset"] = impl_->default_q;
  action["clip"] = YAML::Node(YAML::NodeType::Null);
  auto observation = config["observations"]["joint_pos"];
  observation["params"] = YAML::Node(YAML::NodeType::Map);
  observation["scale"] = std::vector<float>(kJoints, 1.0f);
  observation["clip"] = YAML::Node(YAML::NodeType::Null);
  config["wbc_tracking"]["anchor_body_name"] = impl_->ddc ? "torso_link" : "pelvis";
  config["wbc_tracking"]["orientation_observation_mode"] = "wbo";
  return config;
}

void SuperMimicPolicy::reset()
{
  impl_->history.clear();
  impl_->last_goal.clear();
  impl_->action.assign(kJoints, 0.0f);
  impl_->heading_alignment=Eigen::Quaternionf::Identity();
}

std::vector<float> SuperMimicPolicy::observation(
  const isaaclab::ArticulationData& data, const WbcMotionLoader& motion) const
{
  return impl_->observation(data, motion, nullptr);
}

std::vector<float> SuperMimicPolicy::Impl::observation(
  const isaaclab::ArticulationData& data, const WbcMotionLoader& motion, Eigen::Matrix3f* rotation) const
{
  validateMotion(motion);
  require(data.joint_pos.size() == kJoints && data.joint_vel.size() == kJoints,
          "sensor data requires 29 canonical joints");
  auto measured=data;
  if(ddc)measured.root_quat_w=heading_alignment*data.root_quat_w;
  const auto actual = wbo->evaluate(measured.joint_pos, measured.joint_vel,
                                          measured.root_quat_w, measured.root_ang_vel_b);
  if (rotation) *rotation = actual.rotation_w;
  if (ddc) return ddc->compute(measured, motion, actual, default_q, action);
  if (tracking) {
    std::vector<float> output;
    output.reserve(93);
    append(output, actual.projected_gravity);
    append(output, actual.angular_velocity_b);
    for (size_t i = 0; i < kJoints; ++i) output.push_back(data.joint_pos[i] - default_q[i]);
    append(output, data.joint_vel);
    output.insert(output.end(), action.begin(), action.end());
    return output;
  }
  const auto reference = referenceWbo(*wbo, motion.sampleFrame(motion.frame));
  std::vector<float> output;
  output.reserve(kObs);
  for (size_t i = 0; i < kJoints; ++i) output.push_back(data.joint_pos[i] - default_q[i]);
  append(output, data.joint_vel);
  append(output, actual.angular_velocity_b);
  append(output, actual.projected_gravity);
  output.insert(output.end(), action.begin(), action.end());
  appendRotation(output, actual.rotation_w.transpose() * reference.rotation_w);
  require(output.size() == kObs && std::all_of(output.begin(), output.end(),
          [](float x) { return std::isfinite(x); }), "nonfinite observation");
  return output;
}

std::vector<float> SuperMimicPolicy::goal(const WbcMotionLoader& motion) const
{
  validateMotion(motion);
  if (impl_->ddc) return motion.policyGoal();
  require(!impl_->tracking, "tracking goal requires the measured orientation");
  const int current_index = std::clamp(motion.frame, 0, motion.num_frames - 1);
  const auto current = motion.sampleFrame(current_index);
  const Eigen::Matrix3f pelvis_rotation = current.quaternion.normalized().toRotationMatrix();
  const float fx = pelvis_rotation(0, 0), fy = pelvis_rotation(1, 0);
  const float norm = std::sqrt(fx * fx + fy * fy + 1.0e-9f);
  const float c = fx / norm, s = fy / norm;
  Eigen::Matrix3f heading_inverse;
  heading_inverse << c, s, 0, -s, c, 0, 0, 0, 1;
  const bool freeze_terminal = motion.holding() || motion.frame >= motion.num_frames - 1;
  std::vector<float> output;
  output.reserve(kGoal);
  for (int offset = 1; offset <= 10; ++offset) {
    const int index = current_index + std::min(offset, motion.num_frames - 1 - current_index);
    const auto future = motion.sampleFrame(index, freeze_terminal && index == motion.num_frames - 1);
    const auto reference = referenceWbo(*impl_->wbo, future);
    append(output, heading_inverse * (future.position - current.position));
    appendRotation(output, heading_inverse * reference.rotation_w);
    append(output, future.quaternion.normalized().conjugate() * future.linear_velocity);
    append(output, reference.angular_velocity_b);
    append(output, future.joint_position);
    append(output, (future.joint_velocity * 0.1f).eval());
  }
  require(output.size() == kGoal && std::all_of(output.begin(), output.end(),
          [](float x) { return std::isfinite(x); }), "nonfinite goal");
  return output;
}

std::vector<float> SuperMimicPolicy::step(
  const isaaclab::ArticulationData& data, const WbcMotionLoader& motion)
{
  Eigen::Matrix3f measured_rotation;
  const auto obs = impl_->observation(data, motion, impl_->tracking ? &measured_rotation : nullptr);
  auto reference = impl_->tracking ? impl_->trackingGoal(motion, measured_rotation) : goal(motion);
  std::vector<float> history;
  history.reserve(kHistory * kObs);
  if (impl_->ddc || impl_->tracking) {
    history = obs;
  } else if (impl_->history.empty()) {
    for (size_t i = 0; i < kHistory; ++i) history.insert(history.end(), obs.begin(), obs.end());
  } else {
    history.insert(history.end(), impl_->history.begin() + kObs, impl_->history.end());
    history.insert(history.end(), obs.begin(), obs.end());
  }
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const auto history_shape = impl_->tracking ? std::vector<int64_t>{1,1,93}
    : (impl_->ddc ? std::vector<int64_t>{1,123} : std::vector<int64_t>{1,10,99});
  const std::array<int64_t, 2> goal_shape{1, impl_->tracking ? 640 : (impl_->ddc ? 363 : 730)};
  std::array<Ort::Value, 2> inputs{
    Ort::Value::CreateTensor<float>(memory, history.data(), history.size(), history_shape.data(), history_shape.size()),
    Ort::Value::CreateTensor<float>(memory, reference.data(), reference.size(), goal_shape.data(), goal_shape.size())};
  const std::array<const char*, 2> input_names{impl_->tracking ? "history" : (impl_->ddc ? "obs" : "obs_history"), "goal"};
  const char* output_name = "actions";
  auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(),
                                    inputs.size(), &output_name, 1);
  require(outputs.size() == 1 && outputs.front().IsTensor(), "ONNX returned no actions");
  const auto output_type = outputs.front().GetTensorTypeAndShapeInfo();
  require(output_type.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
          && output_type.GetShape() == std::vector<int64_t>{1, 29}, "invalid ONNX action tensor");
  const float* values = outputs.front().GetTensorData<float>();
  std::vector<float> action(values, values + kJoints), targets(kJoints);
  for (size_t i = 0; i < kJoints; ++i) {
    targets[i] = impl_->default_q[i] + impl_->action_scale[i] * action[i];
    require(std::isfinite(action[i]) && std::isfinite(targets[i]), "nonfinite ONNX action/target");
  }
  impl_->history = std::move(history);
  impl_->last_goal = std::move(reference);
  impl_->action = std::move(action);
  return targets;
}

const std::vector<float>& SuperMimicPolicy::lastHistory() const { return impl_->history; }
const std::vector<float>& SuperMimicPolicy::lastAction() const { return impl_->action; }
const std::vector<float>& SuperMimicPolicy::lastGoal() const { return impl_->last_goal; }

bool SuperMimicPolicy::nominalLifecycle() const {
  return impl_->ddc && impl_->metadata["terminal_recovery"]["lifecycle_version"].as<int>(1)==2;
}
const std::vector<float>& SuperMimicPolicy::nominalPosition() const { return impl_->default_q; }

bool SuperMimicPolicy::bilateralSupportEstimate(const isaaclab::ArticulationData& data) const {
  return impl_->ddc && impl_->ddc->bilateralSupportEstimate(data);
}

void SuperMimicPolicy::recordExecutedTargets(const std::vector<float>& target) {
  require(target.size()==29,"executed target dimension");
  for(size_t i=0;i<29;++i)impl_->action[i]=(target[i]-impl_->default_q[i])/impl_->action_scale[i];
}

void SuperMimicPolicy::alignHeading(const isaaclab::ArticulationData& data,const WbcMotionLoader& motion) {
  if(!nominalLifecycle())return;
  const auto actual=data.root_quat_w.normalized().toRotationMatrix();
  const auto target=motion.base_quat_w().normalized().toRotationMatrix();
  const float offset=std::atan2(target(1,0),target(0,0))-std::atan2(actual(1,0),actual(0,0));
  impl_->heading_alignment=Eigen::Quaternionf(Eigen::AngleAxisf(offset,Eigen::Vector3f::UnitZ()));
}

bool SuperMimicPolicy::cppLifecycleValidated() const {
  const auto& m=impl_->metadata;
  if(!nominalLifecycle() || !m["validation_report_file"] || !m["validation_report_sha256"])return false;
  const auto path=impl_->root_directory/m["validation_report_file"].as<std::string>();
  if(!std::filesystem::is_regular_file(path) || sha256File(path)!=m["validation_report_sha256"].as<std::string>())return false;
  const auto r=YAML::LoadFile(path.string());
  if(r["schema"].as<std::string>("")!="ddc_cpp_lifecycle_validation_v1"
    || r["backend"].as<std::string>("")!="cpp_loopback_dds"
    || r["telemetry_schema"].as<std::string>("")!="ddc_lifecycle_telemetry_v1"
    || r["num_clips"].as<int>(0)!=10 || r["success_count"].as<int>(0)!=10
    || !r["command_guards_enabled"].as<bool>(false)
    || r["reference_pose_freeze_used"].as<bool>(true) || r["hardware_used"].as<bool>(true))return false;
  for(const char* key:{"checkpoint_sha256","policy_sha256","motion_manifest_sha256","selection_sha256","controller_sha256","simulator_sha256"})
    if(!m[key] || r[key].as<std::string>("")!=m[key].as<std::string>())return false;
  if(r["controller_sha256"].as<std::string>()!=sha256File("/proc/self/exe"))return false;
  const auto manifest=YAML::LoadFile((impl_->root_directory/"bundle_manifest.json").string());
  if(r["simulator_sha256"].as<std::string>()!=manifest["simulator_sha256"].as<std::string>())return false;
  const auto selected=m["selected_clips"].as<std::vector<std::string>>();
  const std::set<std::string> expected(selected.begin(),selected.end());
  if(selected.size()!=10 || expected.size()!=10 || r["clips"].size()!=10)return false;
  std::set<std::string> seen;
  for(const auto& clip:r["clips"])
    if(!clip["success"].as<bool>(false) || clip["failures"].size()!=0
      || !seen.insert(clip["clip"].as<std::string>()).second)return false;
  return seen==expected;
}

void SuperMimicPolicy::validateMotionFile(const std::filesystem::path& path) const
{
  if (impl_->ddc || impl_->tracking) require(impl_->reference_hashes.count(sha256File(path)) == 1,
      "Reference belongs to a different export; package this clip with the checkpoint first");
}

}  // namespace wbc_deploy
