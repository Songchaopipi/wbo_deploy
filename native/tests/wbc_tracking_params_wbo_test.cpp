#include "param.h"
#include "FSM/FSMState.h"
#include "wbc_mdp_registrations.h"
#include "wbc_tracking_params.h"
#include "isaaclab/manager/observation_manager.h"

#include <filesystem>
#include <fstream>
#include <iostream>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

int main()
{
  const auto root = std::filesystem::temp_directory_path() / "wbc_tracking_params_wbo_test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root / "policy/params");
  param::config_dir = root;
  std::ofstream defaults(root / "robot_defaults.yaml");
  defaults << "stiffness: [9.0]\ndamping: [8.0]\ndefault_joint_pos: [7.0]\n";
  defaults.close();

  std::ofstream out(root / "policy/params/config.yaml");
  out << R"(
schema_version: wbc_tracking_params_v1
robot_id: g1
policy_step_dt: 0.02
joint_names: [j0]
default_joint_pos: [0.0]
stiffness: [1.0]
damping: [0.1]
action:
  action_mode: reference_residual
  scale: [1.0]
actor_observations:
  ref_base_ang_vel_b: {dim: 3, scale: [1, 1, 1], params: {}}
  ref_gravity_b: {dim: 3, scale: [1, 1, 1], params: {}}
  base_ang_vel: {dim: 3, scale: [1, 1, 1], params: {}}
  projected_gravity: {dim: 3, scale: [1, 1, 1], params: {}}
tracking:
  reference_observation_names: [ref_base_ang_vel_b, ref_gravity_b]
  actor_observation_names: [ref_base_ang_vel_b, ref_gravity_b, base_ang_vel, projected_gravity]
  orientation_observation_mode: wbo
  wbo_model_file: wbo_model.npz
  wbo_polynomial_degree: 3
  wbo_so3_jacobian: left
  wbo_joint_names: [j0]
)";
  out.close();

  const YAML::Node deploy = wbc_deploy::load_policy_config(root / "policy");
  const YAML::Node observations = deploy["observations"];
  if (deploy["default_joint_pos"][0].as<float>() != 0.0f
      || deploy["stiffness"][0].as<float>() != 1.0f
      || deploy["damping"][0].as<float>() != 0.1f) {
    std::cerr << "Robot defaults silently replaced training policy parameters\n";
    return 3;
  }
  const bool mapped = observations["ref_wbo_ang_vel"]
    && observations["ref_wbo_projected_gravity"]
    && observations["wbo_ang_vel"]
    && observations["wbo_projected_gravity"]
    && !observations["ref_base_ang_vel_b"]
    && !observations["base_ang_vel"];
  std::ofstream explicit_defaults(root / "robot_defaults.yaml");
  explicit_defaults << "policy_overrides:\n  stiffness: [2.0]\n  damping: [0.2]\n  default_joint_pos: [0.3]\n";
  explicit_defaults.close();
  const auto overridden = wbc_deploy::load_policy_config(root / "policy");
  if (overridden["stiffness"][0].as<float>() != 2.0f
      || overridden["damping"][0].as<float>() != 0.2f
      || overridden["default_joint_pos"][0].as<float>() != 0.3f) {
    std::cerr << "Explicit policy overrides were not applied\n";
    return 4;
  }
  std::filesystem::remove_all(root);
  if (!mapped) {
    std::cerr << "WBO observation names were not mapped to WBO runtime terms\n";
    return 1;
  }
  wbc_deploy::ensure_mdp_registered();
  for (const char* name : {
         "ref_wbo_ang_vel",
         "ref_wbo_projected_gravity",
         "wbo_ang_vel",
         "wbo_projected_gravity",
         "wbo_orientation_error",
         "wbo_yaw_error_sincos",
         "wbo_angular_velocity_error_w"}) {
    if (!isaaclab::observations_map().count(name)) {
      std::cerr << "Missing WBO observation registration: " << name << '\n';
      return 2;
    }
  }
  return 0;
}
