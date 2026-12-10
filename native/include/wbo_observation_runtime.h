#pragma once

#include "wbo_observation_model.h"

#include <filesystem>
#include <yaml-cpp/yaml.h>

namespace wbc_deploy
{

std::unique_ptr<WboObservationModel> loadNeuralWboObservationModel(
  const YAML::Node& config,
  const std::filesystem::path& params_dir);

void configureWboObservationRuntime(
  const YAML::Node& tracking_config,
  const std::filesystem::path& policy_params_dir);

bool wboObservationRuntimeEnabled();

WboObservation evaluateWboObservation(
  const Eigen::VectorXf& joint_position,
  const Eigen::VectorXf& joint_velocity,
  const Eigen::Quaternionf& base_quaternion_world,
  const Eigen::Vector3f& base_angular_velocity_body);

}  // namespace wbc_deploy
