#include "supermimic_policy.h"
#include "WbcMotionLoader.h"
#include "cnpy.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
const float* requireTable(const cnpy::npz_t& fixture, const char* name, size_t rows, size_t cols)
{
  const auto& data = fixture.at(name);
  if (data.shape != std::vector<size_t>{rows, cols} || data.word_size != sizeof(float))
    throw std::runtime_error(std::string("Invalid fixture dimensions: ") + name);
  return data.data<float>();
}

float maxError(const std::vector<float>& result, const float* raw, size_t width)
{
  if (result.size() != width) throw std::runtime_error("C++ output dimension differs from Python");
  float error = 0.0f;
  for (size_t i = 0; i < width; ++i) {
    if (!std::isfinite(result[i]) || !std::isfinite(raw[i])) throw std::runtime_error("Nonfinite parity result");
    error = std::max(error, std::abs(result[i] - raw[i]));
  }
  return error;
}
}  // namespace

int main(int argc, char** argv)
{
  try {
    if (argc != 4) throw std::runtime_error("Usage: supermimic_tracking_parity BUNDLE REFERENCE FIXTURE");
    const auto fixture = cnpy::npz_load(argv[3]);
    const auto frames = fixture.at("state").shape.at(0);
    if (frames < 200) throw std::runtime_error("At least 200 archived frames are required");
    const auto state = requireTable(fixture, "state", frames, 65);
    const auto observation = requireTable(fixture, "observation", frames, 93);
    const auto goal = requireTable(fixture, "goal", frames, 640);
    const auto action = requireTable(fixture, "action", frames, 29);
    const auto target = requireTable(fixture, "target", frames, 29);
    wbc_deploy::SuperMimicPolicy policy(argv[1], "supermimic_tracking");
    policy.validateMotionFile(argv[2]);
    WbcMotionLoader motion(argv[2], "pelvis", 0.02f);
    if (frames >= static_cast<size_t>(motion.num_frames)) throw std::runtime_error("Fixture exceeds reference length");
    isaaclab::ArticulationData data;
    float obs_err = 0.0f, goal_err = 0.0f, action_err = 0.0f, target_err = 0.0f;
    for (size_t frame = 0; frame < frames; ++frame) {
      const float* sample = state + frame * 65;
      data.root_quat_w = Eigen::Quaternionf(sample[0], sample[1], sample[2], sample[3]);
      data.root_ang_vel_b = Eigen::Map<const Eigen::Vector3f>(sample + 4);
      data.joint_pos = Eigen::Map<const Eigen::VectorXf>(sample + 7, 29);
      data.joint_vel = Eigen::Map<const Eigen::VectorXf>(sample + 36, 29);
      motion.frame = static_cast<int>(frame);
      const auto command = policy.step(data, motion);
      obs_err = std::max(obs_err, maxError(policy.lastHistory(), observation + frame * 93, 93));
      goal_err = std::max(goal_err, maxError(policy.lastGoal(), goal + frame * 640, 640));
      action_err = std::max(action_err, maxError(policy.lastAction(), action + frame * 29, 29));
      target_err = std::max(target_err, maxError(command, target + frame * 29, 29));
    }
    std::cout << std::setprecision(9) << "{\"frames\":" << frames
              << ",\"max_observation_error\":" << obs_err << ",\"max_goal_error\":" << goal_err
              << ",\"max_action_error\":" << action_err << ",\"max_target_error\":" << target_err << "}\n";
    return std::max({obs_err, goal_err, action_err, target_err}) < 1e-4f ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
