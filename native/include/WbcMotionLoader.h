#pragma once

#include "isaaclab/assets/articulation/articulation.h"
#include <Eigen/Dense>

#include <array>
#include <memory>
#include <string>
#include <vector>


struct MotionReferenceFrame
{
  Eigen::Vector3f position, linear_velocity, angular_velocity;
  Eigen::Quaternionf quaternion;
  Eigen::VectorXf joint_position, joint_velocity;
};

class WbcMotionLoader
{
public:
  WbcMotionLoader(
    const std::string& motion_file,
    const std::string& anchor_body_name,
    float step_dt);

  void update(float time);
  void reset(const isaaclab::ArticulationData& data, float t = 0.0f);
  void set_hold(bool hold);
  void setTrackingPreparation(std::shared_ptr<const WbcMotionLoader> preparation,
                              const std::string& source_file);
  float entryFootSeparationError(const isaaclab::ArticulationData& measured) const;
  int startTrackingApproach(const isaaclab::ArticulationData& data, int ramp_frames);
  int preparationFrames() const { return preparation_ ? preparation_->num_frames - 1 : 0; }
  void finishTrackingApproach();
  int trackingGoalIndex(int offset) const;
  MotionReferenceFrame trackingGoalFrame(int offset) const;
  bool holding() const { return hold_; }
  MotionReferenceFrame sampleFrame(int index, bool zero_velocity = false) const;
  std::vector<float> policyGoal() const;

  Eigen::Vector3f anchor_pos_w() const;
  Eigen::Quaternionf anchor_quat_w() const;
  Eigen::Vector3f anchor_lin_vel_w() const;
  Eigen::Vector3f anchor_ang_vel_w() const;
  Eigen::Quaternionf base_quat_w() const;
  Eigen::Vector3f base_ang_vel_w() const;
  Eigen::VectorXf joint_pos() const;
  Eigen::VectorXf joint_vel() const;
  Eigen::VectorXf terminal_joint_vel() const;
  Eigen::Vector3f terminal_anchor_lin_vel_w() const;
  Eigen::Vector3f terminal_anchor_ang_vel_w() const;
  Eigen::Quaternionf terminal_anchor_quat_w() const;
  float ref_base_height(float env_origin_z) const;
  std::vector<float> ref_base_lin_vel_b() const;
  std::vector<float> ref_base_ang_vel_b() const;
  std::vector<float> ref_gravity_b() const;
  std::vector<float> ref_joint_pos() const;
  std::vector<float> ref_joint_vel() const;

  float dt;
  int num_frames;
  float duration;
  int frame;

private:
  MotionReferenceFrame preparationFrame(int index) const;
  std::shared_ptr<const WbcMotionLoader> preparation_;
  // Frame-zero joint origins and axes in pelvis coordinates, in canonical G1 leg order.
  std::array<Eigen::Vector3f, 12> leg_origins_, leg_axes_;
  int anchor_body_index_ = 0;
  bool hold_ = false;
  int approach_frames_ = 0;
  int approach_remaining_ = 0;
  Eigen::VectorXf approach_start_q_;
  Eigen::Quaternionf approach_start_quat_ = Eigen::Quaternionf::Identity();
  Eigen::Quaternionf heading_alignment_ = Eigen::Quaternionf::Identity();
  std::vector<Eigen::Vector3f> anchor_positions_;
  std::vector<Eigen::Quaternionf> anchor_quaternions_;
  std::vector<Eigen::Vector3f> anchor_lin_vels_;
  std::vector<Eigen::Vector3f> anchor_ang_vels_;
  std::vector<Eigen::Quaternionf> base_quaternions_;
  std::vector<Eigen::Vector3f> base_ang_vels_;
  std::vector<Eigen::VectorXf> dof_positions_;
  std::vector<Eigen::VectorXf> dof_velocities_;
  std::vector<float> policy_goals_;
};
