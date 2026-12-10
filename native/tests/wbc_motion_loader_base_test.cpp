#include "WbcMotionLoader.h"
#include "cnpy.h"

#include <Eigen/Geometry>

#include <iostream>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
  if (!condition) throw std::runtime_error(message);
}

void writeMotion(const std::filesystem::path& path, double fps, bool wrong_shape, size_t frames = 2)
{
  const std::vector<double> joints(frames * 29, 0.2);
  const std::vector<double> joint_velocities(frames * 29, 0.7);
  std::vector<double> bodies(frames * 30 * 3, 0.0);
  std::vector<double> quaternions(frames * 30 * 4, 0.0);
  for (size_t index = 0; index < frames * 30; ++index) {
    bodies[index * 3 + 2] = 0.8;
    quaternions[index * 4] = 1.0;
  }
  for (size_t frame = 0; frame < frames; ++frame) {
    const size_t offset = frame * 30 * 4;
    quaternions[offset] = 0.6274532676;
    quaternions[offset + 1] = -0.04307145998;
    quaternions[offset + 2] = 0.08942643553;
    quaternions[offset + 3] = -0.7723019719;
  }
  const std::vector<double> velocities(frames * 30 * 3, 0.1);
  cnpy::npz_save(path.string(), "joint_pos", joints.data(), {frames, 29}, "w");
  cnpy::npz_save(path.string(), "joint_vel", joint_velocities.data(),
    wrong_shape ? std::vector<size_t>{1, 29} : std::vector<size_t>{frames, 29}, "a");
  cnpy::npz_save(path.string(), "body_pos_w", bodies.data(), {frames, 30, 3}, "a");
  cnpy::npz_save(path.string(), "body_quat_w", quaternions.data(), {frames, 30, 4}, "a");
  cnpy::npz_save(path.string(), "body_lin_vel_w", velocities.data(), {frames, 30, 3}, "a");
  cnpy::npz_save(path.string(), "body_ang_vel_w", velocities.data(), {frames, 30, 3}, "a");
  cnpy::npz_save(path.string(), "fps", &fps, {1}, "a");
}

}  // namespace

int main()
{
  const auto directory = std::filesystem::temp_directory_path() / "wbc_motion_loader_validation";
  std::filesystem::create_directories(directory);
  const auto fixture = directory / "heading_fixture.npz";
  writeMotion(fixture, 50.0, false, 64);
  WbcMotionLoader loader(fixture.string(), "torso_link", 0.02f);
  for (int index = 0; index < loader.num_frames; ++index) {
    loader.update(index * loader.dt);
    require(loader.frame == index, "The 50 Hz playback clock skipped a recorded frame");
  }
  loader.update(14.99f * loader.dt);
  require(loader.frame == 14, "A time before the frame boundary advanced playback early");
  loader.update(37.0f * 0.02f);

  const Eigen::Quaternionf expected(
    0.6274532676f, -0.04307145998f, 0.08942643553f, -0.7723019719f);
  const float quaternion_error = loader.base_quat_w().coeffs().isApprox(
    expected.coeffs(), 2.0e-6f) ? 0.0f : 1.0f;
  if (quaternion_error != 0.0f) {
    std::cerr << "Motion loader did not expose the pelvis quaternion\n";
    return 1;
  }
  if (loader.base_quat_w().coeffs().isApprox(loader.anchor_quat_w().coeffs(), 1.0e-4f)) {
    std::cerr << "Pelvis and torso anchor quaternion were incorrectly conflated\n";
    return 2;
  }
  const auto reference_base = loader.base_quat_w();
  const auto reference_anchor = loader.anchor_quat_w();
  const auto reference_omega = loader.base_ang_vel_w();
  const auto reference_local_velocity = loader.ref_base_lin_vel_b();
  const auto reference_gravity = loader.ref_gravity_b();
  const auto reference_joints = loader.joint_pos();
  const auto reference_joint_velocity = loader.joint_vel();
  const int current_frame = loader.frame;
  const auto future = loader.sampleFrame(loader.num_frames - 1);
  require(loader.frame == current_frame && std::abs(future.joint_velocity[0] - 0.7f) < 1.e-6f,
    "Future-frame sampling changed playback or prematurely zeroed terminal velocity");
  const auto held_future = loader.sampleFrame(loader.num_frames - 1, true);
  require(held_future.joint_velocity.isZero() && held_future.linear_velocity.isZero()
      && held_future.angular_velocity.isZero() && held_future.position.isApprox(future.position),
    "Held future sample did not preserve pose and zero reference velocities");
  const Eigen::Quaternionf yaw_rotation(Eigen::AngleAxisf(0.8f, Eigen::Vector3f::UnitZ()));
  isaaclab::ArticulationData data;
  data.root_quat_w = yaw_rotation * reference_base;
  loader.reset(data, 37.0f * 0.02f);
  require(loader.base_quat_w().coeffs().isApprox(data.root_quat_w.coeffs(), 2.0e-6f),
    "Reference pelvis heading was not aligned to robot heading");
  require(loader.anchor_quat_w().coeffs().isApprox((yaw_rotation * reference_anchor).coeffs(), 2.0e-6f),
    "Reference anchor did not follow the same heading alignment");
  require(loader.base_ang_vel_w().isApprox(yaw_rotation * reference_omega, 2.0e-6f),
    "Reference world angular velocity was not rotated with heading");
  const auto local_velocity = loader.ref_base_lin_vel_b();
  const auto gravity = loader.ref_gravity_b();
  for (size_t axis = 0; axis < 3; ++axis) {
    require(std::abs(local_velocity[axis] - reference_local_velocity[axis]) < 2.0e-6f,
      "Heading alignment changed the BF local reference velocity");
    require(std::abs(gravity[axis] - reference_gravity[axis]) < 2.0e-6f,
      "Heading alignment changed the BF reference projected gravity");
  }
  loader.set_hold(true);
  loader.update(loader.duration);
  require(loader.joint_pos().isApprox(reference_joints), "Hold advanced the reference pose");
  require(loader.joint_vel().isZero() && loader.base_ang_vel_w().isZero()
      && loader.anchor_lin_vel_w().isZero() && loader.anchor_ang_vel_w().isZero(),
    "Hold retained a nonzero reference velocity");
  loader.set_hold(false);
  require(loader.joint_vel().isApprox(reference_joint_velocity), "Unhold did not restore reference velocity");
  loader.update(loader.duration);
  require(loader.frame == loader.num_frames - 1 && loader.joint_vel().isZero()
      && loader.base_ang_vel_w().isZero() && loader.anchor_lin_vel_w().isZero(),
    "Terminal sample did not freeze reference velocities");
  const auto terminal_pose = loader.joint_pos();
  const auto terminal_position = loader.anchor_pos_w();
  loader.set_hold(true);
  loader.update(loader.duration + 3600.0f);
  require(loader.frame == loader.num_frames - 1 && loader.joint_pos().isApprox(terminal_pose)
      && loader.anchor_pos_w().isApprox(terminal_position) && loader.joint_vel().isZero(),
    "Long terminal hold changed the final reference frame");

  // The actor previews 45 frames ahead. Preparation must never reveal a
  // moving frame until the measured settle gate explicitly releases it.
  data.joint_pos = Eigen::VectorXf::Constant(29, -0.6f);
  data.joint_vel = Eigen::VectorXf::Zero(29);
  loader.reset(data);
  const auto original = loader.sampleFrame(0);
  loader.startTrackingApproach(data, 50);
  loader.update(-50.0f * loader.dt);
  require(loader.trackingGoalFrame(0).joint_position.isApprox(data.joint_pos)
      && loader.trackingGoalFrame(0).quaternion.angularDistance(data.root_quat_w) < 1.e-5f,
    "Approach did not start at the measured robot pose");
  loader.update(-20.0f * loader.dt);
  const auto intermediate = loader.trackingGoalFrame(0);
  require(loader.frame == 0 && intermediate.joint_position[0] > data.joint_pos[0]
      && intermediate.joint_position[0] < original.joint_position[0]
      && intermediate.joint_velocity[0] > 0.0f,
    "Approach did not advance toward the clip while preserving the original frame index");
  const auto preview = loader.trackingGoalFrame(20);
  require(preview.joint_position.isApprox(original.joint_position)
      && preview.joint_velocity.isZero()
      && preview.quaternion.angularDistance(original.quaternion) < 1.e-5f,
    "Approach preview altered the first recorded sample");
  loader.update(1.f);
  for (int offset = 0; offset <= 45; offset += 5) {
    const auto frozen = loader.trackingGoalFrame(offset);
    require(loader.frame == 0 && frozen.joint_position.isApprox(original.joint_position)
        && frozen.joint_velocity.isZero() && frozen.angular_velocity.isZero()
        && frozen.quaternion.angularDistance(original.quaternion) < 1.e-5f,
        "Moving clip preview leaked into measured first-frame preparation");
  }
  loader.finishTrackingApproach();
  loader.update(0.0f);
  require(loader.trackingGoalFrame(0).joint_velocity.isApprox(original.joint_velocity),
    "Playback did not restore the recorded joint velocity at frame zero");
  loader.reset(data);
  loader.update(-loader.dt);
  require(loader.trackingGoalFrame(0).joint_position.isApprox(original.joint_position),
    "A previous approach leaked into the next playback");

  const auto clip = directory / "double.npz";
  writeMotion(clip, 50.0, false);
  WbcMotionLoader converted(clip.string(), "torso_link", 0.02f);
  require(std::abs(converted.joint_pos()[0] - 0.2f) < 1.0e-6f,
    "Float64 motion was not converted correctly");
  converted.update(converted.duration);
  require(converted.joint_vel().isZero()
      && std::abs(converted.terminal_joint_vel()[0] - 0.7f) < 1.0e-6f
      && converted.terminal_anchor_lin_vel_w().norm() > 0.0f
      && converted.terminal_anchor_ang_vel_w().norm() > 0.0f,
    "Terminal hold hid the original endpoint velocities from safety guards");
  const auto wrong_fps = directory / "wrong_fps.npz";
  writeMotion(wrong_fps, 60.0, false);
  bool rejected_fps = false;
  try { WbcMotionLoader invalid(wrong_fps.string(), "torso_link", 0.02f); }
  catch (const std::runtime_error&) { rejected_fps = true; }
  require(rejected_fps, "Motion with incompatible fps was accepted");
  const auto wrong_shape = directory / "wrong_shape.npz";
  writeMotion(wrong_shape, 50.0, true);
  bool rejected_shape = false;
  try { WbcMotionLoader invalid(wrong_shape.string(), "torso_link", 0.02f); }
  catch (const std::runtime_error&) { rejected_shape = true; }
  require(rejected_shape, "Motion with incompatible frame dimensions was accepted");
  std::filesystem::remove_all(directory);
  return 0;
}
