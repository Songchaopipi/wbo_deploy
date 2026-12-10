#include "motion_npz.h"
#include "g1_body_names.h"

#include <spdlog/spdlog.h>
#include <zlib.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <array>
#include <memory>
#include <regex>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::array<const char*, 29> kG1JointNames = {
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
  "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
  "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
  "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
  "right_wrist_yaw_joint"
};

struct ZipCentralEntry {
  std::string name;
  uint32_t local_header_offset = 0;
  uint32_t compr_bytes = 0;
  uint32_t uncompr_bytes = 0;
  uint16_t compr_method = 0;
};

struct MissingNpzKey : std::runtime_error { using std::runtime_error::runtime_error; };
struct ObjectNames : std::runtime_error { using std::runtime_error::runtime_error; };

size_t npy_header_size(const unsigned char* buffer, size_t bytes)
{
  if (bytes < 12 || std::memcmp(buffer, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("motion NPZ contains an invalid NPY header");
  }
  if (buffer[6] != 1) throw std::runtime_error("motion NPZ requires NPY format version 1");
  const size_t prefix = buffer[6] == 1 ? 10 : 12;
  uint32_t length = 0;
  std::memcpy(&length, buffer + 8, prefix - 8);
  if (length > 1024 * 1024) throw std::runtime_error("motion NPZ NPY header is too large");
  return prefix + length;
}

std::string npy_dtype(const unsigned char* buffer, size_t bytes)
{
  const size_t length = npy_header_size(buffer, bytes);
  if (length > bytes) throw std::runtime_error("motion NPZ truncated NPY header");
  const size_t prefix = buffer[6] == 1 ? 10 : 12;
  const std::string header(reinterpret_cast<const char*>(buffer + prefix), length - prefix);
  static const std::regex pattern("['\"]descr['\"]\\s*:\\s*['\"]([<>=|][A-Za-z?][0-9]*)['\"]");
  std::smatch match;
  if (!std::regex_search(header, match, pattern)) {
    throw std::runtime_error("motion NPZ unsupported NPY dtype descriptor");
  }
  const std::string dtype = match[1];
  if (dtype.front() == '>') throw std::runtime_error("motion NPZ big-endian arrays are unsupported");
  return dtype;
}

std::string stored_npy_dtype(FILE* file)
{
  const long offset = ftell(file);
  std::array<unsigned char, 12> prefix{};
  if (fread(prefix.data(), 1, prefix.size(), file) != prefix.size()) {
    throw std::runtime_error("motion NPZ truncated NPY header");
  }
  const size_t length = npy_header_size(prefix.data(), prefix.size());
  std::vector<unsigned char> header(length);
  fseek(file, offset, SEEK_SET);
  if (fread(header.data(), 1, header.size(), file) != header.size()) {
    throw std::runtime_error("motion NPZ truncated NPY header");
  }
  fseek(file, offset, SEEK_SET);
  return npy_dtype(header.data(), header.size());
}

void require_supported_dtype(const std::string& dtype, const std::string& key)
{
  const char kind = dtype[1];
  if (key == "body_names" || key == "joint_names") {
    if (kind == 'O') throw ObjectNames("Legacy object/pickle motion names require canonical G1 order");
    if (kind == 'S' || kind == 'U') return;
  } else if (kind == 'f' || (key == "fps" && (kind == 'i' || kind == 'u'))) {
    if (dtype.substr(2) == "4" || dtype.substr(2) == "8") return;
  }
  throw std::runtime_error("motion NPZ unsupported dtype " + dtype + " for " + key);
}

cnpy::NpyArray normalize_dtype(cnpy::NpyArray array, const std::string& dtype, const std::string& key)
{
  if (dtype[1] == 'U') {
    cnpy::NpyArray names(array.shape, array.word_size / 4, false);
    for (size_t index = 0; index < array.num_vals * names.word_size; ++index) {
      const uint32_t value = array.data<uint32_t>()[index];
      if (value > 127) throw std::runtime_error("motion NPZ G1 names must contain ASCII characters");
      names.data<char>()[index] = static_cast<char>(value);
    }
    return names;
  }
  if (key == "fps" && (dtype[1] == 'i' || dtype[1] == 'u')) {
    cnpy::NpyArray converted(array.shape, sizeof(float), false);
    for (size_t index = 0; index < array.num_vals; ++index) {
      if (dtype[1] == 'i') {
        converted.data<float>()[index] = array.word_size == 4
          ? static_cast<float>(array.data<int32_t>()[index])
          : static_cast<float>(array.data<int64_t>()[index]);
      } else {
        converted.data<float>()[index] = array.word_size == 4
          ? static_cast<float>(array.data<uint32_t>()[index])
          : static_cast<float>(array.data<uint64_t>()[index]);
      }
    }
    return converted;
  }
  return array;
}

std::vector<ZipCentralEntry> read_zip_central_directory(FILE* fp)
{
  uint16_t nrecs = 0;
  size_t global_header_size = 0;
  size_t global_header_offset = 0;
  cnpy::parse_zip_footer(fp, nrecs, global_header_size, global_header_offset);

  std::vector<ZipCentralEntry> entries;
  entries.reserve(nrecs);
  fseek(fp, static_cast<long>(global_header_offset), SEEK_SET);

  for (uint16_t i = 0; i < nrecs; ++i) {
    std::vector<char> header(46);
    if (fread(&header[0], sizeof(char), 46, fp) != 46) {
      throw std::runtime_error("motion NPZ: central directory fread failed");
    }

    const uint32_t sig = *reinterpret_cast<uint32_t*>(&header[0]);
    if (sig != 0x02014b50U) {
      throw std::runtime_error("motion NPZ: bad central directory signature");
    }

    ZipCentralEntry entry;
    entry.compr_method = *reinterpret_cast<uint16_t*>(&header[10]);
    entry.compr_bytes = *reinterpret_cast<uint32_t*>(&header[20]);
    entry.uncompr_bytes = *reinterpret_cast<uint32_t*>(&header[24]);
    const uint16_t name_len = *reinterpret_cast<uint16_t*>(&header[28]);
    const uint16_t extra_len = *reinterpret_cast<uint16_t*>(&header[30]);
    const uint16_t comment_len = *reinterpret_cast<uint16_t*>(&header[32]);
    entry.local_header_offset = *reinterpret_cast<uint32_t*>(&header[42]);

    entry.name.resize(name_len);
    if (fread(&entry.name[0], sizeof(char), name_len, fp) != name_len) {
      throw std::runtime_error("motion NPZ: central directory name fread failed");
    }
    fseek(fp, extra_len + comment_len, SEEK_CUR);
    entries.push_back(std::move(entry));
  }
  return entries;
}

void seek_to_zip_entry_data(FILE* fp, const ZipCentralEntry& entry)
{
  fseek(fp, static_cast<long>(entry.local_header_offset), SEEK_SET);

  std::vector<char> local_header(30);
  if (fread(&local_header[0], sizeof(char), 30, fp) != 30) {
    throw std::runtime_error("motion NPZ: local header fread failed");
  }

  const uint16_t name_len = *reinterpret_cast<uint16_t*>(&local_header[26]);
  const uint16_t extra_len = *reinterpret_cast<uint16_t*>(&local_header[28]);
  fseek(fp, name_len + extra_len, SEEK_CUR);
}

cnpy::NpyArray load_stored_npy(FILE* fp, const std::string& key)
{
  const std::string dtype = stored_npy_dtype(fp);
  require_supported_dtype(dtype, key);
  std::vector<size_t> shape;
  size_t word_size = 0;
  bool fortran_order = false;
  cnpy::parse_npy_header(fp, word_size, shape, fortran_order);
  if (dtype[1] == 'U') word_size *= 4;

  cnpy::NpyArray arr(shape, word_size, fortran_order);
  const size_t nread = fread(arr.data<char>(), 1, arr.num_bytes(), fp);
  if (nread != arr.num_bytes()) {
    throw std::runtime_error("motion NPZ: stored array fread failed");
  }
  return normalize_dtype(arr, dtype, key);
}

cnpy::NpyArray load_deflated_npy(FILE* fp, uint32_t compr_bytes, uint32_t uncompr_bytes, const std::string& key)
{
  std::vector<unsigned char> buffer_compr(compr_bytes);
  std::vector<unsigned char> buffer_uncompr(uncompr_bytes);
  const size_t nread = fread(&buffer_compr[0], 1, compr_bytes, fp);
  if (nread != compr_bytes) {
    throw std::runtime_error("motion NPZ: compressed payload fread failed");
  }

  z_stream d_stream{};
  d_stream.zalloc = Z_NULL;
  d_stream.zfree = Z_NULL;
  d_stream.opaque = Z_NULL;
  d_stream.avail_in = 0;
  d_stream.next_in = Z_NULL;
  inflateInit2(&d_stream, -MAX_WBITS);

  d_stream.avail_in = compr_bytes;
  d_stream.next_in = &buffer_compr[0];
  d_stream.avail_out = uncompr_bytes;
  d_stream.next_out = &buffer_uncompr[0];
  const int result = inflate(&d_stream, Z_FINISH);
  inflateEnd(&d_stream);
  if (result != Z_STREAM_END || d_stream.total_out != uncompr_bytes) {
    throw std::runtime_error("motion NPZ invalid compressed NPY payload");
  }

  const std::string dtype = npy_dtype(buffer_uncompr.data(), buffer_uncompr.size());
  require_supported_dtype(dtype, key);

  std::vector<size_t> shape;
  size_t word_size = 0;
  bool fortran_order = false;
  cnpy::parse_npy_header(&buffer_uncompr[0], word_size, shape, fortran_order);
  if (dtype[1] == 'U') word_size *= 4;

  cnpy::NpyArray array(shape, word_size, fortran_order);
  if (array.num_bytes() > uncompr_bytes - npy_header_size(buffer_uncompr.data(), buffer_uncompr.size())) {
    throw std::runtime_error("motion NPZ truncated NPY array");
  }
  const size_t offset = uncompr_bytes - array.num_bytes();
  memcpy(
    array.data<unsigned char>(),
    &buffer_uncompr[0] + offset,
    array.num_bytes());
  return normalize_dtype(array, dtype, key);
}

cnpy::NpyArray load_npz_array(const std::string& path, const std::string& key)
{
  std::unique_ptr<FILE, decltype(&fclose)> owned_file(fopen(path.c_str(), "rb"), &fclose);
  FILE* fp = owned_file.get();
  if (!fp) {
    throw std::runtime_error("motion NPZ: unable to open " + path);
  }

  const auto entries = read_zip_central_directory(fp);
  for (const auto& entry : entries) {
    std::string name = entry.name;
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".npy") == 0) {
      name.erase(name.end() - 4, name.end());
    }
    if (name != key) {
      continue;
    }

    seek_to_zip_entry_data(fp, entry);
    cnpy::NpyArray array = (entry.compr_method == 0)
      ? load_stored_npy(fp, key)
      : load_deflated_npy(fp, entry.compr_bytes, entry.uncompr_bytes, key);
    return array;
  }

  throw MissingNpzKey("motion NPZ: key '" + key + "' not found in " + path);
}

cnpy::NpyArray load_required(const std::string& path, const char* key)
{
  try {
    return load_npz_array(path, key);
  } catch (const std::exception& e) {
    throw std::runtime_error(
      std::string("motion NPZ missing or unreadable key '") + key + "': " + e.what());
  }
}

bool try_load_optional(const std::string& path, const char* key, cnpy::NpyArray& out)
{
  try {
    out = load_npz_array(path, key);
    return true;
  } catch (const MissingNpzKey&) {
    return false;
  } catch (const ObjectNames&) {
    spdlog::warn("NPZ {} uses legacy object {}; assuming canonical G1 order", path, key);
    return false;
  }
}

cnpy::NpyArray normalized_float_array(const cnpy::NpyArray& source, const char* key)
{
  if (source.fortran_order || (source.word_size != sizeof(float) && source.word_size != sizeof(double))) {
    throw std::runtime_error(std::string("motion NPZ '") + key + "' requires a C-contiguous float32/float64 array");
  }
  cnpy::NpyArray result(source.shape, sizeof(float), false);
  for (size_t index = 0; index < source.num_vals; ++index) {
    const float value = source.word_size == sizeof(float)
      ? source.data<float>()[index] : static_cast<float>(source.data<double>()[index]);
    if (!std::isfinite(value)) {
      throw std::runtime_error(std::string("motion NPZ '") + key + "' contains a nonfinite value");
    }
    result.data<float>()[index] = value;
  }
  return result;
}

void require_shape(const cnpy::NpyArray& array, const char* key, const std::vector<size_t>& expected)
{
  if (array.shape != expected) {
    throw std::runtime_error(std::string("motion NPZ '") + key + "' has an incompatible shape");
  }
}

std::vector<std::string> string_values(const cnpy::NpyArray& names)
{
  if (names.shape.size() != 1 || names.fortran_order || names.word_size == 0) {
    throw std::runtime_error("motion NPZ names must be a one-dimensional string array");
  }
  std::vector<std::string> result;
  for (size_t index = 0; index < names.shape[0]; ++index) {
    std::string name(names.data<char>() + index * names.word_size, names.word_size);
    const auto nul = name.find('\0');
    if (nul != std::string::npos) name.resize(nul);
    if (name.rfind("robot/", 0) == 0) name.erase(0, 6);
    result.push_back(name);
  }
  return result;
}

}  // namespace

MotionNpzArrays load_motion_npz(const std::string& path)
{
  MotionNpzArrays arrays;
  arrays.joint_pos = load_required(path, "joint_pos");
  arrays.joint_vel = load_required(path, "joint_vel");
  arrays.body_pos_w = load_required(path, "body_pos_w");
  arrays.body_quat_w = load_required(path, "body_quat_w");
  arrays.body_lin_vel_w = load_required(path, "body_lin_vel_w");
  arrays.body_ang_vel_w = load_required(path, "body_ang_vel_w");
  arrays.has_body_names = try_load_optional(path, "body_names", arrays.body_names);
  if (arrays.joint_pos.shape.size() != 2 || arrays.joint_pos.shape[0] == 0
      || arrays.joint_pos.shape[1] != 29 || arrays.body_pos_w.shape.size() != 3
      || arrays.body_pos_w.shape[1] == 0) {
    throw std::runtime_error("motion NPZ requires nonempty 29-joint and body trajectories");
  }
  const size_t frames = arrays.joint_pos.shape[0];
  const size_t bodies = arrays.body_pos_w.shape[1];
  require_shape(arrays.joint_vel, "joint_vel", {frames, 29});
  require_shape(arrays.body_pos_w, "body_pos_w", {frames, bodies, 3});
  require_shape(arrays.body_quat_w, "body_quat_w", {frames, bodies, 4});
  require_shape(arrays.body_lin_vel_w, "body_lin_vel_w", {frames, bodies, 3});
  require_shape(arrays.body_ang_vel_w, "body_ang_vel_w", {frames, bodies, 3});
  arrays.joint_pos = normalized_float_array(arrays.joint_pos, "joint_pos");
  arrays.joint_vel = normalized_float_array(arrays.joint_vel, "joint_vel");
  arrays.body_pos_w = normalized_float_array(arrays.body_pos_w, "body_pos_w");
  arrays.body_quat_w = normalized_float_array(arrays.body_quat_w, "body_quat_w");
  arrays.body_lin_vel_w = normalized_float_array(arrays.body_lin_vel_w, "body_lin_vel_w");
  arrays.body_ang_vel_w = normalized_float_array(arrays.body_ang_vel_w, "body_ang_vel_w");
  for (size_t index = 0; index < frames * bodies; ++index) {
    const float* quaternion = arrays.body_quat_w.data<float>() + 4 * index;
    const float norm_squared = quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1]
      + quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3];
    if (norm_squared < 1.0e-8f || std::abs(norm_squared - 1.0f) > 0.1f) {
      throw std::runtime_error("motion NPZ contains an invalid body quaternion");
    }
  }
  cnpy::NpyArray fps;
  if (try_load_optional(path, "fps", fps)) {
    if (fps.num_vals != 1) throw std::runtime_error("motion NPZ fps must be a scalar");
    arrays.fps = normalized_float_array(fps, "fps").data<float>()[0];
    if (arrays.fps <= 0.0f) throw std::runtime_error("motion NPZ fps must be positive");
  } else {
    spdlog::warn("NPZ missing fps; assuming policy step_dt sampling for {}", path);
  }
  if (!arrays.has_body_names && bodies != G1_FULL_BODY_NAMES.size()) {
    throw std::runtime_error("motion NPZ without body_names requires the canonical 30-body G1 layout");
  }
  if (arrays.has_body_names) require_shape(arrays.body_names, "body_names", {bodies});
  cnpy::NpyArray joint_names;
  if (try_load_optional(path, "joint_names", joint_names)) {
    validate_g1_joint_order(string_values(joint_names));
    arrays.joint_order_verified = true;
  } else {
    spdlog::warn("NPZ joint order cannot be verified from metadata; assuming canonical 29-joint G1 order for {}", path);
  }
  if (try_load_optional(path, "policy_goal", arrays.policy_goal)) {
    require_shape(arrays.policy_goal, "policy_goal", {frames, 363});
    arrays.policy_goal = normalized_float_array(arrays.policy_goal, "policy_goal");
  }
  return arrays;
}

void validate_g1_joint_order(const std::vector<std::string>& joint_names)
{
  if (joint_names.size() != kG1JointNames.size()) {
    throw std::runtime_error("Expected the canonical 29-joint G1 policy/clip order");
  }
  for (size_t index = 0; index < joint_names.size(); ++index) {
    if (joint_names[index] != kG1JointNames[index]) {
      throw std::runtime_error("G1 joint order mismatch at index " + std::to_string(index)
        + "; expected " + kG1JointNames[index] + ", got " + joint_names[index]);
    }
  }
}

std::vector<float> load_motion_joint_pos_at(const std::string& path, size_t frame_index)
{
  const MotionNpzArrays arrays = load_motion_npz(path);
  if (arrays.joint_pos.shape.size() != 2) {
    throw std::runtime_error("joint_pos must be [T, num_joints] in " + path);
  }
  const size_t num_frames = arrays.joint_pos.shape[0];
  const size_t num_joints = arrays.joint_pos.shape[1];
  if (frame_index >= num_frames) {
    throw std::runtime_error(
      "Frame index " + std::to_string(frame_index) + " out of range in " + path);
  }

  std::vector<float> joint_pos(num_joints);
  const float* base = arrays.joint_pos.data<float>() + frame_index * num_joints;
  for (size_t j = 0; j < num_joints; ++j) {
    joint_pos[j] = base[j];
  }
  return joint_pos;
}

std::filesystem::path resolve_clip_path(
  const std::filesystem::path& clips_dir,
  const std::string& clip_name)
{
  if (clip_name.find('/') != std::string::npos
      || (clip_name.size() >= 4
          && clip_name.compare(clip_name.size() - 4, 4, ".npz") == 0)) {
    auto path = std::filesystem::path(clip_name);
    if (path.is_relative()) {
      path = clips_dir / path;
    }
    return path;
  }
  return clips_dir / (clip_name + ".npz");
}

int resolve_anchor_body_index(
  const cnpy::NpyArray* body_names,
  const std::string& anchor_name)
{
  if (body_names != nullptr) {
    const auto names = string_values(*body_names);
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == anchor_name) {
        return static_cast<int>(i);
      }
    }
    throw std::runtime_error("Anchor body '" + anchor_name + "' not found in explicit motion body_names");
  }

  for (size_t i = 0; i < G1_FULL_BODY_NAMES.size(); ++i) {
    if (G1_FULL_BODY_NAMES[i] == anchor_name) {
      if (body_names == nullptr) {
        spdlog::warn(
          "NPZ missing body_names; using built-in G1 body list for anchor '{}'",
          anchor_name);
      }
      return static_cast<int>(i);
    }
  }

  throw std::runtime_error("Anchor body '" + anchor_name + "' not found in motion clip");
}
