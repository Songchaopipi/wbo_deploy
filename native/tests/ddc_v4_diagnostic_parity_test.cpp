#include "WbcMotionLoader.h"
#include "cnpy.h"
#include "ddc_observation.h"
#include "supermimic_policy.h"
#include "wbo_observation_model.h"
#include "onnxruntime_cxx_api.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const std::string& message)
{
  if (!condition) throw std::runtime_error(message);
}

void close(const std::vector<float>& actual, const float* expected, const char* label, float tolerance = 3.e-5f)
{
  for (size_t i = 0; i < actual.size(); ++i) {
    require(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i])
      < tolerance + 2.e-5f * std::abs(expected[i]), std::string(label)
      + " column " + std::to_string(i) + " actual=" + std::to_string(actual[i])
      + " expected=" + std::to_string(expected[i]));
  }
}
}  // namespace

int main()
{
  try {
    const std::filesystem::path root(DDC_V4_DIAGNOSTIC);
    const auto config = YAML::LoadFile((root / "params/config.json").string());
    require(config["diagnostic_only"].as<bool>() && config["initialized_only"].as<bool>(),
            "cross-model fixture must stay explicitly diagnostic");
    bool refused = false;
    try { wbc_deploy::SuperMimicPolicy formal(root, "ddc"); }
    catch (const std::exception& error) {
      refused = std::string(error.what()).find("training status") != std::string::npos;
    }
    require(refused, "formal loader accepted the initialized cross-model actor");
    // Deliberately exercise low-level numeric components: this is never a
    // deployable policy bundle and does not change its training identity.
    const auto names = config["joint_names"].as<std::vector<std::string>>();
    wbc_deploy::WboObservationModel wbo(root / "params/wbo_v4.onnx", names,
      config["wbo_joint_names"].as<std::vector<std::string>>());
    wbc_deploy::DdcObservation observation(YAML::LoadFile((root / "params/fk.json").string()));
    WbcMotionLoader motion((root / "motions/reference.npz").string(), "torso_link", .02f);
    const auto fixture = cnpy::npz_load((root / "params/feature_parity.npz").string());
    const auto q0 = config["default_joint_pos"].as<std::vector<float>>();
    const auto scale = config["action_scale"].as<std::vector<float>>();
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "v4_ddc_diagnostic");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
    Ort::Session actor(env, (root / "params/policy.onnx").c_str(), options);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 2> obs_shape{1, 123}, goal_shape{1, 363};
    const std::array<const char*, 2> input_names{"obs", "goal"};
    const char* output_name = "actions";
    const auto samples = fixture.at("snapshot_q").shape[0];
    require(samples >= 6, "missing complete-observation diagnostic cases");
    for (size_t index = 0; index < samples; ++index) {
      isaaclab::ArticulationData data;
      data.joint_pos = Eigen::Map<const Eigen::VectorXf>(fixture.at("snapshot_q").data<float>() + 29 * index, 29);
      data.joint_vel = Eigen::Map<const Eigen::VectorXf>(fixture.at("snapshot_dq").data<float>() + 29 * index, 29);
      const auto* quat = fixture.at("snapshot_quat").data<float>() + 4 * index;
      data.root_quat_w = Eigen::Quaternionf(quat[0], quat[1], quat[2], quat[3]);
      data.root_ang_vel_b = Eigen::Map<const Eigen::Vector3f>(fixture.at("snapshot_gyro").data<float>() + 3 * index);
      motion.update(fixture.at("snapshot_frame").data<int>()[index] * .02f + 1.e-6f);
      const auto actual_wbo = wbo.evaluate(data.joint_pos, data.joint_vel, data.root_quat_w, data.root_ang_vel_b);
      auto obs = observation.compute(data, motion, actual_wbo, q0, std::vector<float>(29, 0.f));
      auto goal = motion.policyGoal();
      require(obs.size() == 123 && goal.size() == 363, "DDC observation/goal shape changed");
      close(obs, fixture.at("expected_obs").data<float>() + index * 123, "observation");
      close(goal, fixture.at("expected_goal").data<float>() + index * 363, "goal");
      std::array<Ort::Value, 2> inputs{
        Ort::Value::CreateTensor<float>(memory, obs.data(), obs.size(), obs_shape.data(), obs_shape.size()),
        Ort::Value::CreateTensor<float>(memory, goal.data(), goal.size(), goal_shape.data(), goal_shape.size())};
      auto outputs = actor.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), 2, &output_name, 1);
      const auto* values = outputs[0].GetTensorData<float>();
      const std::vector<float> actions(values, values + 29);
      close(actions, fixture.at("expected_actions").data<float>() + index * 29, "actions", 2.e-4f);
      std::vector<float> targets(29);
      for (size_t joint = 0; joint < 29; ++joint) targets[joint] = q0[joint] + scale[joint] * actions[joint];
      close(targets, fixture.at("expected_targets").data<float>() + index * 29, "targets", 2.e-4f);
      close(observation.compute(data, motion, actual_wbo, q0, actions),
            fixture.at("expected_obs_after").data<float>() + index * 123, "last action");
    }
    std::cout << "NWBO-v4 diagnostic ORT1.22 parity OK: " << samples
              << " snapshots, obs123/goal363/action29; formal initialization refused\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
