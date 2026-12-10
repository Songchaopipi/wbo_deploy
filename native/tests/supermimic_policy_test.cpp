#include "supermimic_policy.h"

#include "WbcMotionLoader.h"
#include "cnpy.h"
#include "onnxruntime_cxx_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SUPERMIMIC_TEST_BUNDLE_PATH
#error Define SUPERMIMIC_TEST_BUNDLE_PATH to the SuperMimic bundle root
#endif
#ifndef SUPERMIMIC_TEST_MOTION_PATH
#error Define SUPERMIMIC_TEST_MOTION_PATH to idle_vigilance_start_R_001__A502_M.npz
#endif
#ifndef SUPERMIMIC_TEST_FIXTURE_PATH
#error Define SUPERMIMIC_TEST_FIXTURE_PATH to supermimic_feature_parity.npz
#endif
#ifndef HISTORY_GOAL_POLICY_FAMILY
#define HISTORY_GOAL_POLICY_FAMILY "supermimic"
#endif

namespace
{

void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

void close(
  const std::vector<float>& actual, const float* expected,
  const std::string& label, float atol = 3.0e-6f, float rtol = 2.0e-6f)
{
  for (size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i])
        || std::abs(actual[i] - expected[i]) > atol + rtol * std::abs(expected[i])) {
      throw std::runtime_error(label + " at " + std::to_string(i)
        + ": actual=" + std::to_string(actual[i])
        + ", expected=" + std::to_string(expected[i]));
    }
  }
}

cnpy::NpyArray fixture(const char* key)
{
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
    std::fopen(SUPERMIMIC_TEST_FIXTURE_PATH, "rb"), &std::fclose);
  require(file != nullptr, "Cannot open golden fixture");
  auto read = [&](void* data, size_t size) {
    require(std::fread(data, 1, size, file.get()) == size, "Truncated fixture");
  };
  auto u16 = [](const unsigned char* bytes) {
    return static_cast<uint16_t>(bytes[0] | static_cast<uint16_t>(bytes[1]) << 8);
  };
  auto u32 = [](const unsigned char* bytes) {
    return static_cast<uint32_t>(bytes[0]) | static_cast<uint32_t>(bytes[1]) << 8
      | static_cast<uint32_t>(bytes[2]) << 16 | static_cast<uint32_t>(bytes[3]) << 24;
  };
  uint16_t records = 0;
  size_t directory_size = 0, offset = 0;
  cnpy::parse_zip_footer(file.get(), records, directory_size, offset);
  std::fseek(file.get(), offset, SEEK_SET);
  for (uint16_t i = 0; i < records; ++i) {
    std::array<unsigned char, 46> central{};
    read(central.data(), central.size());
    require(u32(central.data()) == 0x02014b50U, "Bad fixture ZIP directory");
    std::string name(u16(central.data() + 28), '\0');
    read(name.data(), name.size());
    std::fseek(file.get(), u16(central.data() + 30) + u16(central.data() + 32), SEEK_CUR);
    if (name != std::string(key) + ".npy") continue;
    const size_t compressed_size = u32(central.data() + 20), size = u32(central.data() + 24);
    std::fseek(file.get(), u32(central.data() + 42), SEEK_SET);
    std::array<unsigned char, 30> local{};
    read(local.data(), local.size());
    std::fseek(file.get(), u16(local.data() + 26) + u16(local.data() + 28), SEEK_CUR);
    std::vector<unsigned char> compressed(compressed_size), payload(size);
    read(compressed.data(), compressed.size());
    const auto method = u16(central.data() + 10);
    if (method == 0) {
      require(compressed_size == size, "Fixture stored array size");
      payload = std::move(compressed);
    } else {
      require(method == 8, "Unsupported fixture compression");
      z_stream stream{};
      require(inflateInit2(&stream, -MAX_WBITS) == Z_OK, "Fixture inflate init");
      stream.next_in = compressed.data();
      stream.avail_in = compressed.size();
      stream.next_out = payload.data();
      stream.avail_out = payload.size();
      const int result = inflate(&stream, Z_FINISH);
      inflateEnd(&stream);
      require(result == Z_STREAM_END && stream.total_out == size, "Fixture inflate");
    }
    require(size >= 10 && std::memcmp(payload.data(), "\x93NUMPY", 6) == 0
            && payload[6] == 1, "Invalid fixture NPY");
    size_t word_size = 0;
    std::vector<size_t> shape;
    bool fortran = false;
    cnpy::parse_npy_header(payload.data(), word_size, shape, fortran);
    const size_t header_size = 10 + u16(payload.data() + 8);
    require(!fortran && header_size <= size && (word_size == 4 || word_size == 8),
            "Fixture numeric array dtype");
    cnpy::NpyArray array(shape, word_size, false);
    require(array.num_bytes() == size - header_size, "Fixture array size");
    std::memcpy(array.data<char>(), payload.data() + header_size, array.num_bytes());
    return array;
  }
  throw std::runtime_error(std::string("Missing fixture key: ") + key);
}

isaaclab::ArticulationData snapshot(size_t index)
{
  const auto q = fixture("snapshot_q");
  const auto dq = fixture("snapshot_dq");
  const auto quat = fixture("snapshot_quat");
  const auto gyro = fixture("snapshot_gyro");
  isaaclab::ArticulationData data;
  data.joint_pos = Eigen::Map<const Eigen::VectorXf>(q.data<float>() + index * 29, 29);
  data.joint_vel = Eigen::Map<const Eigen::VectorXf>(dq.data<float>() + index * 29, 29);
  const float* wxyz = quat.data<float>() + index * 4;
  data.root_quat_w = Eigen::Quaternionf(wxyz[0], wxyz[1], wxyz[2], wxyz[3]);
  data.root_ang_vel_b = Eigen::Map<const Eigen::Vector3f>(gyro.data<float>() + index * 3);
  return data;
}

std::vector<float> referenceInference(std::vector<float> history, std::vector<float> goal)
{
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "supermimic_test");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
  const auto path = std::filesystem::path(SUPERMIMIC_TEST_BUNDLE_PATH) / "params/policy.onnx";
  Ort::Session session(env, path.c_str(), options);
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<int64_t, 3> history_shape{1, 10, 99};
  const std::array<int64_t, 2> goal_shape{1, 730};
  std::array<Ort::Value, 2> inputs{
    Ort::Value::CreateTensor<float>(memory, history.data(), history.size(),
                                   history_shape.data(), history_shape.size()),
    Ort::Value::CreateTensor<float>(memory, goal.data(), goal.size(),
                                   goal_shape.data(), goal_shape.size())};
  const std::array<const char*, 2> names{"obs_history", "goal"};
  const char* output_name = "actions";
  auto outputs = session.Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(),
                            inputs.size(), &output_name, 1);
  const float* output = outputs.front().GetTensorData<float>();
  return {output, output + 29};
}

void featureParity(wbc_deploy::SuperMimicPolicy& policy, WbcMotionLoader& motion)
{
  const auto frames = fixture("frames");
  const auto observations = fixture("observations");
  const auto goals = fixture("goals");
  const auto held_goals = fixture("held_goals");
  require(frames.word_size == sizeof(int64_t), "Fixture frames must be int64");
  require(observations.shape == std::vector<size_t>{frames.num_vals, 99}, "Fixture obs shape");
  require(goals.shape == std::vector<size_t>{frames.num_vals, 730}, "Fixture goal shape");
  for (size_t i = 0; i < frames.num_vals; ++i) {
    policy.reset();
    motion.set_hold(false);
    motion.frame = static_cast<int>(frames.data<int64_t>()[i]);
    auto expected_obs = std::vector<float>(observations.data<float>() + i * 99,
                                          observations.data<float>() + (i + 1) * 99);
    // Golden snapshots use arbitrary previous actions; reset must provide zeros.
    std::fill(expected_obs.begin() + 64, expected_obs.begin() + 93, 0.0f);
    auto data = snapshot(i);
    const auto actual_obs = policy.observation(data, motion);
    require(actual_obs.size() == 99, "Observation must be 99D");
    close(actual_obs, expected_obs.data(), "Golden observation " + std::to_string(i));
    const auto actual_goal = policy.goal(motion);
    require(actual_goal.size() == 730, "Goal must be 730D");
    const auto& expected_goals = motion.frame >= motion.num_frames - 1 ? held_goals : goals;
    close(actual_goal, expected_goals.data<float>() + i * 730,
          "Golden goal " + std::to_string(i));
    motion.set_hold(true);
    close(policy.goal(motion), held_goals.data<float>() + i * 730,
          "Golden held goal " + std::to_string(i));
    close(policy.observation(data, motion), expected_obs.data(), "Hold preserves observation");
    motion.set_hold(false);

    data.root_pos_w.setConstant(std::numeric_limits<float>::quiet_NaN());
    data.root_lin_vel_b.setConstant(std::numeric_limits<float>::quiet_NaN());
    close(policy.observation(data, motion), actual_obs.data(), "Unused root position/velocity");
  }
}

void inferenceAndHistory(wbc_deploy::SuperMimicPolicy& policy, WbcMotionLoader& motion)
{
  motion.set_hold(false);
  motion.frame = 0;
  policy.reset();
  require(policy.lastAction() == std::vector<float>(29, 0.0f), "Reset previous action");
  require(policy.lastHistory().empty(), "Reset must discard old history");
  const auto data = snapshot(0);
  const auto obs = policy.observation(data, motion);
  const auto goal = policy.goal(motion);
  std::vector<float> expected_history;
  for (int i = 0; i < 10; ++i) expected_history.insert(expected_history.end(), obs.begin(), obs.end());
  const auto expected_action = referenceInference(expected_history, goal);
  const auto targets = policy.step(data, motion);
  require(targets.size() == 29, "Target size");
  require(policy.lastHistory().size() == 990, "History size");
  close(policy.lastHistory(), expected_history.data(), "First observation repeated ten times", 0, 0);
  close(policy.lastAction(), expected_action.data(), "Actual ONNX actions", 2.0e-5f, 2.0e-5f);
  const auto cfg = policy.deploymentConfig();
  const auto defaults = cfg["default_joint_pos"].as<std::vector<float>>();
  const auto scale = cfg["actions"]["JointPositionAction"]["scale"].as<std::vector<float>>();
  std::vector<float> expected_targets(29);
  for (size_t j = 0; j < 29; ++j) expected_targets[j] = defaults[j] + scale[j] * expected_action[j];
  close(targets, expected_targets.data(), "Default plus scaled action", 2.0e-5f, 2.0e-5f);
  auto next_obs = policy.observation(data, motion);
  close(std::vector<float>(next_obs.begin() + 64, next_obs.begin() + 93),
        policy.lastAction().data(), "Previous action feedback", 0, 0);
  for (size_t tick = 0; tick < 12; ++tick) {
    const auto next = snapshot((tick + 1) % 3);
    next_obs = policy.observation(next, motion);
    expected_history.erase(expected_history.begin(), expected_history.begin() + 99);
    expected_history.insert(expected_history.end(), next_obs.begin(), next_obs.end());
    policy.step(next, motion);
    close(policy.lastHistory(), expected_history.data(), "Newest-last streaming history", 0, 0);
  }
  auto bad_data = data;
  bad_data.joint_pos[0] = std::numeric_limits<float>::quiet_NaN();
  const auto history_before = policy.lastHistory();
  const auto action_before = policy.lastAction();
  bool rejected = false;
  try { policy.step(bad_data, motion); }
  catch (const std::exception&) { rejected = true; }
  require(rejected, "Nonfinite sensors must be rejected");
  require(policy.lastHistory() == history_before && policy.lastAction() == action_before,
          "Failed step must not change history or previous action");
  policy.reset();
  const auto repeated = policy.step(data, motion);
  close(repeated, targets.data(), "Reset inference is deterministic", 0, 0);
}

}  // namespace

int main()
{
  try {
    wbc_deploy::SuperMimicPolicy policy(SUPERMIMIC_TEST_BUNDLE_PATH, HISTORY_GOAL_POLICY_FAMILY);
    WbcMotionLoader motion(SUPERMIMIC_TEST_MOTION_PATH, "pelvis", 0.02f);
    const auto cfg = policy.deploymentConfig();
    require(cfg["step_dt"].as<float>() == 0.02f, "Control timestep");
    require(cfg["wbc_tracking"]["anchor_body_name"].as<std::string>() == "pelvis", "Pelvis anchor");
    const auto ids = cfg["joint_ids_map"].as<std::vector<int>>();
    require(ids.size() == 29, "Canonical SDK mapping size");
    for (int i = 0; i < 29; ++i) require(ids[i] == i, "Canonical SDK joint mapping");
    featureParity(policy, motion);
    inferenceAndHistory(policy, motion);
    std::cout << "SuperMimic native feature parity, ONNX inference, history and reset passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
