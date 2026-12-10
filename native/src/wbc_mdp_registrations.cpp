#include "State_WbcTracking.h"

#include "motion_reference_obs.h"
#include "wbc_mdp_registrations.h"
#include "wbo_observation_runtime.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <cmath>

namespace isaaclab {
namespace mdp {

namespace {

float motion_env_origin_z(ManagerBasedRLEnv* env)
{
  return env->cfg["wbc_tracking"]["env_origin_z"].as<float>(0.0f);
}

#define REGISTER_MOTION_REF(name) \
  REGISTER_OBSERVATION(name) \
  { \
    return wbc_deploy::motion_reference_observation( \
      *State_WbcTracking::motion, #name, motion_env_origin_z(env)); \
  }

}  // namespace

REGISTER_MOTION_REF(ref_base_height)
REGISTER_MOTION_REF(ref_base_lin_vel_b)
REGISTER_MOTION_REF(ref_base_ang_vel_b)
REGISTER_MOTION_REF(ref_gravity_b)
REGISTER_MOTION_REF(ref_wbo_ang_vel)
REGISTER_MOTION_REF(ref_wbo_projected_gravity)
REGISTER_MOTION_REF(ref_joint_pos)
REGISTER_MOTION_REF(ref_joint_vel)

REGISTER_OBSERVATION(command)
{
  return wbc_deploy::motion_reference_stack(
    *State_WbcTracking::motion, motion_env_origin_z(env));
}

REGISTER_OBSERVATION(wbo_ang_vel)
{
  const auto& data = env->robot->data;
  const Eigen::Vector3f value = wbc_deploy::evaluateWboObservation(
    data.joint_pos,
    data.joint_vel,
    data.root_quat_w,
    data.root_ang_vel_b).angular_velocity_b;
  return {value.x(), value.y(), value.z()};
}

REGISTER_OBSERVATION(wbo_projected_gravity)
{
  const auto& data = env->robot->data;
  const Eigen::Vector3f value = wbc_deploy::evaluateWboObservation(
    data.joint_pos,
    data.joint_vel,
    data.root_quat_w,
    data.root_ang_vel_b).projected_gravity;
  return {value.x(), value.y(), value.z()};
}

REGISTER_OBSERVATION(wbo_orientation_error)
{
  const auto& data = env->robot->data;
  const auto actual = wbc_deploy::evaluateWboObservation(
    data.joint_pos, data.joint_vel, data.root_quat_w, data.root_ang_vel_b);
  const auto reference = wbc_deploy::referenceWboObservationForDeploy(
    *State_WbcTracking::motion);
  const Eigen::Matrix3f relative = actual.rotation_w.transpose() * reference.rotation_w;
  Eigen::AngleAxisf aa(relative);
  Eigen::Vector3f value = Eigen::Vector3f::Zero();
  if (aa.angle() >= 1.0e-7f) value = aa.angle() * aa.axis();
  return {value.x(), value.y(), value.z()};
}

REGISTER_OBSERVATION(wbo_yaw_error_sincos)
{
  const auto& data = env->robot->data;
  const auto actual = wbc_deploy::evaluateWboObservation(
    data.joint_pos, data.joint_vel, data.root_quat_w, data.root_ang_vel_b);
  const auto reference = wbc_deploy::referenceWboObservationForDeploy(
    *State_WbcTracking::motion);
  const Eigen::Vector2f actual_heading = actual.rotation_w.block<2, 1>(0, 0);
  const Eigen::Vector2f reference_heading = reference.rotation_w.block<2, 1>(0, 0);
  const float cross = actual_heading.x() * reference_heading.y()
    - actual_heading.y() * reference_heading.x();
  const float yaw = std::atan2(cross, actual_heading.dot(reference_heading));
  return {std::sin(yaw), std::cos(yaw)};
}

REGISTER_OBSERVATION(wbo_angular_velocity_error_w)
{
  const auto& data = env->robot->data;
  const auto actual = wbc_deploy::evaluateWboObservation(
    data.joint_pos, data.joint_vel, data.root_quat_w, data.root_ang_vel_b);
  const auto reference = wbc_deploy::referenceWboObservationForDeploy(
    *State_WbcTracking::motion);
  const Eigen::Vector3f actual_w = data.root_quat_w.normalized() * actual.angular_velocity_b;
  const Eigen::Vector3f reference_w = State_WbcTracking::motion->base_quat_w().normalized()
    * reference.angular_velocity_b;
  const Eigen::Vector3f value = reference_w - actual_w;
  return {value.x(), value.y(), value.z()};
}

class ReferenceJointPositionAction : public JointAction
{
public:
  ReferenceJointPositionAction(YAML::Node cfg, ManagerBasedRLEnv* env)
  : JointAction(cfg, env) {}

  void process_actions(std::vector<float> actions) override
  {
    JointAction::process_actions(actions);
    auto loader = State_WbcTracking::motion;
    const Eigen::VectorXf q_ref = loader->joint_pos();
    for (int i = 0; i < _action_dim; ++i) {
      _processed_actions[i] += q_ref[i];
    }
  }
};

REGISTER_ACTION(ReferenceJointPositionAction);

}  // namespace mdp
}  // namespace isaaclab

namespace wbc_deploy {

void ensure_mdp_registered() {}

}  // namespace wbc_deploy
