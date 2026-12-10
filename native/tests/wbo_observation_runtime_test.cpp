#include "wbo_observation_runtime.h"

#include <yaml-cpp/yaml.h>

#include <iostream>

int main()
{
  YAML::Node base;
  base["orientation_observation_mode"] = "base";
  wbc_deploy::configureWboObservationRuntime(base, ".");
  if (wbc_deploy::wboObservationRuntimeEnabled()) {
    std::cerr << "Base policy unexpectedly enabled WBO runtime\n";
    return 1;
  }

  YAML::Node wbo;
  wbo["orientation_observation_mode"] = "wbo";
  wbo["wbo_model_file"] = WBO_TEST_MODEL_PATH;
  wbo["wbo_polynomial_degree"] = 3;
  wbo["wbo_so3_jacobian"] = "left";
  wbo["joint_names"] = YAML::Load(
    "[left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, "
    "left_ankle_pitch_joint, left_ankle_roll_joint, right_hip_pitch_joint, "
    "right_hip_roll_joint, right_hip_yaw_joint, right_knee_joint, "
    "right_ankle_pitch_joint, right_ankle_roll_joint, waist_yaw_joint, "
    "waist_roll_joint, waist_pitch_joint, left_shoulder_pitch_joint, "
    "left_shoulder_roll_joint, left_shoulder_yaw_joint, left_elbow_joint, "
    "left_wrist_roll_joint, left_wrist_pitch_joint, left_wrist_yaw_joint, "
    "right_shoulder_pitch_joint, right_shoulder_roll_joint, "
    "right_shoulder_yaw_joint, right_elbow_joint, right_wrist_roll_joint, "
    "right_wrist_pitch_joint, right_wrist_yaw_joint]");
  wbo["wbo_joint_names"] = YAML::Load(
    "[left_hip_pitch_joint, left_hip_roll_joint, left_hip_yaw_joint, left_knee_joint, "
    "right_hip_pitch_joint, right_hip_roll_joint, right_hip_yaw_joint, "
    "right_knee_joint, waist_yaw_joint, waist_roll_joint, waist_pitch_joint, "
    "left_shoulder_pitch_joint, left_shoulder_roll_joint, left_shoulder_yaw_joint, "
    "left_elbow_joint, right_shoulder_pitch_joint, right_shoulder_roll_joint, "
    "right_shoulder_yaw_joint, right_elbow_joint]");

  wbc_deploy::configureWboObservationRuntime(wbo, ".");
  if (!wbc_deploy::wboObservationRuntimeEnabled()) {
    std::cerr << "WBO policy did not enable WBO runtime\n";
    return 2;
  }
  wbo["wbo_model_family"] = "legacy_polynomial";
  wbc_deploy::configureWboObservationRuntime(wbo, ".");
  if (!wbc_deploy::wboObservationRuntimeEnabled()) return 3;
  // A family typo must not silently select the polynomial backend.
  wbo["wbo_model_family"] = "nwbo_unknown";
  bool rejected = false;
  try {
    wbc_deploy::configureWboObservationRuntime(wbo, ".");
  } catch (const std::runtime_error& error) {
    rejected = std::string(error.what()).find("model family") != std::string::npos;
  }
  if (!rejected) {
    std::cerr << "Unknown WBO model family was accepted\n";
    return 3;
  }
  return 0;
}
