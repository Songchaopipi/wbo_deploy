#include "WbcMotionLoader.h"

#include "motion_npz.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace {

constexpr std::array<float, 3> kGravityW = {0.0f, 0.0f, -1.0f};

std::array<float, 3> quatApplyInverse(
  const Eigen::Quaternionf& q,
  const std::array<float, 3>& v)
{
  const Eigen::Vector3f out = q.conjugate() * Eigen::Vector3f(v[0], v[1], v[2]);
  return {out.x(), out.y(), out.z()};
}

float heading(const Eigen::Quaternionf& quaternion)
{
  const Eigen::Vector3f forward = quaternion.normalized() * Eigen::Vector3f::UnitX();
  if (forward.head<2>().squaredNorm() < 1.0e-8f) {
    const Eigen::Vector3f left = quaternion.normalized() * Eigen::Vector3f::UnitY();
    return std::atan2(-left.x(), left.y());
  }
  return std::atan2(forward.y(), forward.x());
}

}  // namespace

WbcMotionLoader::WbcMotionLoader(
  const std::string& motion_file,
  const std::string& anchor_body_name,
  float step_dt)
: dt(step_dt)
{
  if (!std::isfinite(dt) || dt <= 0.0f) {
    throw std::runtime_error("Motion policy step_dt must be finite and positive");
  }
  const MotionNpzArrays arrays = load_motion_npz(motion_file);
  if (arrays.policy_goal.num_vals) {
    const auto* values = arrays.policy_goal.data<float>();
    policy_goals_.assign(values, values + arrays.policy_goal.num_vals);
  }
  if (arrays.fps > 0.0f && std::abs(arrays.fps * dt - 1.0f) > 1.0e-4f) {
    throw std::runtime_error("Motion fps does not match policy step_dt; resample the clip before deployment");
  }
  anchor_body_index_ = resolve_anchor_body_index(
    arrays.has_body_names ? &arrays.body_names : nullptr,
    anchor_body_name);

  const auto& body_pos_w = arrays.body_pos_w;
  const auto& body_quat_w = arrays.body_quat_w;
  const auto& body_lin_vel_w = arrays.body_lin_vel_w;
  const auto& body_ang_vel_w = arrays.body_ang_vel_w;
  const auto& joint_pos = arrays.joint_pos;
  const auto& joint_vel = arrays.joint_vel;

  const size_t num_frames_npz = body_pos_w.shape[0];
  const int num_bodies = static_cast<int>(body_pos_w.shape[1]);
  const int num_joints = static_cast<int>(joint_pos.shape[1]);
  const size_t body_stride_pos = static_cast<size_t>(num_bodies) * 3;
  const size_t body_stride_quat = static_cast<size_t>(num_bodies) * 4;
  const int ab = anchor_body_index_;
  const int base_body = resolve_anchor_body_index(
    arrays.has_body_names ? &arrays.body_names : nullptr, "pelvis");
  if (ab < 0 || ab >= num_bodies || base_body < 0 || base_body >= num_bodies) {
    throw std::runtime_error("Motion body layout does not contain the configured anchor and pelvis");
  }

  for (size_t i = 0; i < num_frames_npz; ++i) {
    const float* pos_base = body_pos_w.data<float>() + i * body_stride_pos;
    anchor_positions_.emplace_back(
      pos_base[ab * 3 + 0], pos_base[ab * 3 + 1], pos_base[ab * 3 + 2]);

    const float* quat_base = body_quat_w.data<float>() + i * body_stride_quat;
    anchor_quaternions_.emplace_back(
      quat_base[ab * 4 + 0],
      quat_base[ab * 4 + 1],
      quat_base[ab * 4 + 2],
      quat_base[ab * 4 + 3]);
    base_quaternions_.emplace_back(
      quat_base[base_body * 4 + 0],
      quat_base[base_body * 4 + 1],
      quat_base[base_body * 4 + 2],
      quat_base[base_body * 4 + 3]);
    anchor_quaternions_.back().normalize();
    base_quaternions_.back().normalize();

    const float* lin_base = body_lin_vel_w.data<float>() + i * body_stride_pos;
    anchor_lin_vels_.emplace_back(
      lin_base[ab * 3 + 0], lin_base[ab * 3 + 1], lin_base[ab * 3 + 2]);

    const float* ang_base = body_ang_vel_w.data<float>() + i * body_stride_pos;
    anchor_ang_vels_.emplace_back(
      ang_base[ab * 3 + 0], ang_base[ab * 3 + 1], ang_base[ab * 3 + 2]);
    base_ang_vels_.emplace_back(
      ang_base[base_body * 3 + 0],
      ang_base[base_body * 3 + 1],
      ang_base[base_body * 3 + 2]);

    Eigen::VectorXf jp(num_joints);
    Eigen::VectorXf jv(num_joints);
    for (int j = 0; j < num_joints; ++j) {
      jp[j] = joint_pos.data<float>()[i * num_joints + j];
      jv[j] = joint_vel.data<float>()[i * num_joints + j];
    }
    dof_positions_.push_back(jp);
    dof_velocities_.push_back(jv);
  }

  num_frames = static_cast<int>(num_frames_npz);
  duration = num_frames * dt;
  frame = 0;
  update(0.0f);
}

std::vector<float> WbcMotionLoader::policyGoal() const
{
  if (policy_goals_.size() != static_cast<size_t>(num_frames) * 363)
    throw std::runtime_error("DDC requires an exported source/recovery363 goal table");
  const auto begin = policy_goals_.begin() + std::clamp(frame, 0, num_frames - 1) * 363;
  return {begin, begin + 363};
}

void WbcMotionLoader::update(float time)
{
  if (!std::isfinite(time)) {
    throw std::runtime_error("Motion time must be finite");
  }
  if (hold_) return;
  approach_remaining_ = std::clamp(static_cast<int>(std::lround(-time / dt)), 0, approach_frames_);
  const float phase = approach_frames_ > 0 ? 0.f : std::clamp(time, 0.0f, duration);
  const float f = phase / dt;
  // The policy clock generates n*dt. Float division can turn that exact
  // timestamp into e.g. 14.999999 frames, duplicating frame 14 and skipping 15.
  const int nearest = static_cast<int>(std::round(f));
  const int index = phase == nearest * dt ? nearest : static_cast<int>(std::floor(f));
  frame = std::min(index, num_frames - 1);
}

void WbcMotionLoader::reset(
  const isaaclab::ArticulationData& data,
  float t)
{
  if (!data.root_quat_w.coeffs().allFinite()
      || data.root_quat_w.norm() < 1.0e-6f) {
    throw std::runtime_error("Cannot align motion to an invalid robot pelvis quaternion");
  }
  approach_frames_ = 0;
  hold_ = false;
  heading_alignment_ = Eigen::Quaternionf::Identity();
  update(t);
  const float yaw = heading(data.root_quat_w) - heading(base_quaternions_[frame]);
  heading_alignment_ = Eigen::Quaternionf(Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()));
}

void WbcMotionLoader::setTrackingPreparation(std::shared_ptr<const WbcMotionLoader> preparation,
                                             const std::string& source_file)
{
  if (!preparation || preparation.get() == this || preparation->num_frames < 2
      || preparation->duration > 30.f || preparation->dt != dt)
    throw std::runtime_error("Invalid tracking preparation duration or frame rate");
  const auto end = preparation->sampleFrame(preparation->num_frames - 1);
  const auto first = sampleFrame(0);
  if ((end.joint_position - first.joint_position).cwiseAbs().maxCoeff() > 1.e-4f
      || end.quaternion.angularDistance(first.quaternion) > .01f
      || end.joint_velocity.cwiseAbs().maxCoeff() > .05f)
    throw std::runtime_error("Tracking preparation must finish at the stationary original frame zero");
  const auto source = load_motion_npz(source_file);
  if (!source.has_body_names || !source.joint_order_verified)
    throw std::runtime_error("First-frame foot placement requires named G1 links and canonical joint order");
  const int pelvis = resolve_anchor_body_index(&source.body_names, "pelvis");
  const float* positions = source.body_pos_w.data<float>();
  const float* quaternions = source.body_quat_w.data<float>();
  const Eigen::Vector3f origin = Eigen::Map<const Eigen::Vector3f>(positions + 3 * pelvis);
  const auto pelvis_inverse = first.quaternion.conjugate();
  const std::array<int, 6> axis{1, 0, 2, 1, 1, 0};
  const std::array<std::string, 6> links{"hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"};
  for (int j = 0; j < 12; ++j) {
    const auto name = (j < 6 ? "left_" : "right_") + links[j % 6] + "_link";
    const int body = resolve_anchor_body_index(&source.body_names, name);
    const auto p = Eigen::Map<const Eigen::Vector3f>(positions + 3 * body);
    const auto* wxyz = quaternions + 4 * body;
    const Eigen::Quaternionf rotation(wxyz[0], wxyz[1], wxyz[2], wxyz[3]);
    leg_origins_[j] = pelvis_inverse * (p - origin);
    leg_axes_[j] = pelvis_inverse * rotation.normalized() * Eigen::Vector3f::Unit(axis[j % 6]);
  }
  preparation_ = std::move(preparation);
}

float WbcMotionLoader::entryFootSeparationError(const isaaclab::ArticulationData& measured) const
{
  if (!preparation_) return 0.f;
  std::array<Eigen::Vector3f, 2> ankle;
  for (int side = 0; side < 2; ++side) {
    const int start = 6 * side;
    ankle[side] = leg_origins_[start + 5];
    // All six revolute joint anchors lie at their named link origin. Apply the
    // encoder deviations in reverse chain order to the reference ankle point.
    for (int j = start + 4; j >= start; --j) {
      const Eigen::AngleAxisf change(measured.joint_pos[j] - dof_positions_.front()[j], leg_axes_[j]);
      ankle[side] = leg_origins_[j] + change * (ankle[side] - leg_origins_[j]);
    }
  }
  const auto heading_frame = [](const Eigen::Quaternionf& root, const Eigen::Vector3f& local) -> Eigen::Vector3f {
    return Eigen::AngleAxisf(-heading(root), Eigen::Vector3f::UnitZ()) * (root * local);
  };
  const auto desired = heading_frame(base_quaternions_.front(), leg_origins_[5] - leg_origins_[11]);
  const auto actual = heading_frame(measured.root_quat_w, ankle[0] - ankle[1]);
  return (actual - desired).head<2>().norm();
}

MotionReferenceFrame WbcMotionLoader::preparationFrame(int index) const
{
  auto sample = preparation_->sampleFrame(index);
  sample.quaternion = heading_alignment_ * sample.quaternion;
  sample.position = heading_alignment_ * sample.position;
  sample.linear_velocity = heading_alignment_ * sample.linear_velocity;
  sample.angular_velocity = heading_alignment_ * sample.angular_velocity;
  return sample;
}

int WbcMotionLoader::startTrackingApproach(const isaaclab::ArticulationData& data, int frames)
{
  if (frames <= 0 || data.joint_pos.size() != dof_positions_.front().size()
      || !data.joint_pos.allFinite()) {
    throw std::runtime_error("Invalid tracking approach start");
  }
  approach_frames_ = frames + preparationFrames();
  approach_remaining_ = approach_frames_;
  approach_start_q_ = data.joint_pos;
  approach_start_quat_ = data.root_quat_w.normalized();
  return approach_frames_;
}

void WbcMotionLoader::finishTrackingApproach()
{
  approach_frames_ = 0;
  approach_remaining_ = 0;
}

int WbcMotionLoader::trackingGoalIndex(int offset) const
{
  // During entry the actor may preview the synthetic approach, ending at a
  // stationary frame zero. Only measured readiness releases the real motion.
  const int last = approach_frames_ > 0 ? 0 : num_frames - 1;
  return std::min(frame + offset - approach_remaining_, last);
}

MotionReferenceFrame WbcMotionLoader::trackingGoalFrame(int offset) const
{
  const int index = trackingGoalIndex(offset);
  if (index >= 0) return sampleFrame(index, holding() || approach_frames_ > 0);
  const int preparation_frames = preparationFrames();
  const int ramp_index = index + preparation_frames;
  if (preparation_ && ramp_index >= 0) return preparationFrame(ramp_index);
  auto target = preparation_ ? preparationFrame(0) : sampleFrame(0);
  const int ramp_frames = approach_frames_ - preparation_frames;
  const float u = 1.0f + static_cast<float>(ramp_index) / ramp_frames;
  const float weight = u * u * (3.0f - 2.0f * u);
  const float rate = 6.0f * u * (1.0f - u) / (ramp_frames * dt);
  const Eigen::VectorXf delta = target.joint_position - approach_start_q_;
  target.joint_velocity = rate * delta;
  target.joint_position = approach_start_q_ + weight * delta;
  target.quaternion = approach_start_quat_.slerp(weight, target.quaternion);
  return target;
}

void WbcMotionLoader::set_hold(bool hold)
{
  hold_ = hold;
}

MotionReferenceFrame WbcMotionLoader::sampleFrame(int index, bool zero_velocity) const
{
  index = std::clamp(index, 0, num_frames - 1);
  MotionReferenceFrame reference;
  reference.position = heading_alignment_ * anchor_positions_[index];
  reference.quaternion = heading_alignment_ * base_quaternions_[index];
  reference.linear_velocity = heading_alignment_ * anchor_lin_vels_[index];
  reference.angular_velocity = heading_alignment_ * base_ang_vels_[index];
  reference.joint_position = dof_positions_[index];
  reference.joint_velocity = dof_velocities_[index];
  if (zero_velocity) {
    reference.linear_velocity.setZero();
    reference.angular_velocity.setZero();
    reference.joint_velocity.setZero();
  }
  return reference;
}

Eigen::Vector3f WbcMotionLoader::anchor_pos_w() const
{
  return heading_alignment_ * anchor_positions_[frame];
}

Eigen::Quaternionf WbcMotionLoader::anchor_quat_w() const
{
  return heading_alignment_ * anchor_quaternions_[frame];
}

Eigen::Vector3f WbcMotionLoader::anchor_lin_vel_w() const
{
  if (hold_ || frame == num_frames - 1) return Eigen::Vector3f::Zero();
  return heading_alignment_ * anchor_lin_vels_[frame];
}

Eigen::Vector3f WbcMotionLoader::anchor_ang_vel_w() const
{
  if (hold_ || frame == num_frames - 1) return Eigen::Vector3f::Zero();
  return heading_alignment_ * anchor_ang_vels_[frame];
}

Eigen::Quaternionf WbcMotionLoader::base_quat_w() const
{
  if (approach_remaining_) return trackingGoalFrame(0).quaternion;
  return heading_alignment_ * base_quaternions_[frame];
}

Eigen::Vector3f WbcMotionLoader::base_ang_vel_w() const
{
  if (hold_ || frame == num_frames - 1) return Eigen::Vector3f::Zero();
  return heading_alignment_ * base_ang_vels_[frame];
}

Eigen::VectorXf WbcMotionLoader::joint_pos() const
{
  return dof_positions_[frame];
}

Eigen::VectorXf WbcMotionLoader::joint_vel() const
{
  if (hold_ || frame == num_frames - 1) return Eigen::VectorXf::Zero(dof_velocities_[frame].size());
  return dof_velocities_[frame];
}

Eigen::VectorXf WbcMotionLoader::terminal_joint_vel() const
{
  return dof_velocities_.back();
}

Eigen::Vector3f WbcMotionLoader::terminal_anchor_lin_vel_w() const
{
  return heading_alignment_ * anchor_lin_vels_.back();
}

Eigen::Quaternionf WbcMotionLoader::terminal_anchor_quat_w() const
{
  return heading_alignment_ * anchor_quaternions_.back();
}

Eigen::Vector3f WbcMotionLoader::terminal_anchor_ang_vel_w() const
{
  return heading_alignment_ * anchor_ang_vels_.back();
}

float WbcMotionLoader::ref_base_height(float env_origin_z) const
{
  return anchor_pos_w().z() - env_origin_z;
}

std::vector<float> WbcMotionLoader::ref_base_lin_vel_b() const
{
  const Eigen::Quaternionf q = anchor_quat_w();
  const std::array<float, 3> lin_w = {
    anchor_lin_vel_w().x(), anchor_lin_vel_w().y(), anchor_lin_vel_w().z()};
  const auto lin_b = quatApplyInverse(q, lin_w);
  return {lin_b[0], lin_b[1], lin_b[2]};
}

std::vector<float> WbcMotionLoader::ref_base_ang_vel_b() const
{
  const Eigen::Quaternionf q = anchor_quat_w();
  const std::array<float, 3> ang_w = {
    anchor_ang_vel_w().x(), anchor_ang_vel_w().y(), anchor_ang_vel_w().z()};
  const auto ang_b = quatApplyInverse(q, ang_w);
  return {ang_b[0], ang_b[1], ang_b[2]};
}

std::vector<float> WbcMotionLoader::ref_gravity_b() const
{
  const Eigen::Quaternionf q = anchor_quat_w();
  const auto grav_b = quatApplyInverse(q, kGravityW);
  return {grav_b[0], grav_b[1], grav_b[2]};
}

std::vector<float> WbcMotionLoader::ref_joint_pos() const
{
  const Eigen::VectorXf jp = joint_pos();
  std::vector<float> out(jp.size());
  for (int i = 0; i < jp.size(); ++i) {
    out[i] = jp[i];
  }
  return out;
}

std::vector<float> WbcMotionLoader::ref_joint_vel() const
{
  const Eigen::VectorXf jv = joint_vel();
  std::vector<float> out(jv.size());
  for (int i = 0; i < jv.size(); ++i) {
    out[i] = jv[i];
  }
  return out;
}
