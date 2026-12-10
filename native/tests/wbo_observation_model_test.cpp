#include "wbo_observation_model.h"

#include <Eigen/Geometry>

#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace
{

const std::vector<std::string> kJointNames = {
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
  "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
  "right_wrist_pitch_joint", "right_wrist_yaw_joint"};

const std::vector<std::string> kWboJointNames = {
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
  "right_hip_yaw_joint", "right_knee_joint", "waist_yaw_joint",
  "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint", "right_elbow_joint"};

Eigen::VectorXf vectorFrom(const std::vector<float>& values)
{
  return Eigen::Map<const Eigen::VectorXf>(values.data(), values.size());
}

bool near(const Eigen::Vector3f& actual, const Eigen::Vector3f& expected, float tol)
{
  if ((actual - expected).cwiseAbs().maxCoeff() <= tol) {
    return true;
  }
  std::cerr << "actual=" << actual.transpose()
            << " expected=" << expected.transpose() << '\n';
  return false;
}

}  // namespace

int main()
{
  const Eigen::VectorXf q = vectorFrom({
    -0.05035140365f, 0.435448885f, 0.1662457138f, 0.4348283708f,
    -0.1504193693f, -0.2617999613f, -0.2816290855f, -0.4684877098f,
    0.1158630699f, 0.2250517607f, -0.02869036049f, 0.2617999613f,
    -0.08089919388f, 0.07090968639f, 0.09560687095f, -0.07797189802f,
    0.6327910423f, -0.3921060562f, 0.1592058539f, 0.01807884499f,
    -0.09544024616f, 0.08070914447f, 0.1044883952f, -0.5552215576f,
    0.7498682141f, 0.8961393833f, 0.1667093486f, 0.001972603146f,
    0.09451365471f});
  const Eigen::VectorXf qdot = vectorFrom({
    0.6060070395f, -0.5348987579f, -0.6928049326f, 0.1415103674f,
    -4.438109398f, -0.378182888f, 0.6465710402f, -1.060891151f,
    1.114682913f, -9.034446716f, 1.199599147f, 0.0f, 0.1597365439f,
    -0.6125984788f, -0.06074868143f, -1.734994411f, 4.162678242f,
    -2.023661137f, 1.589179754f, -0.9185736775f, -0.4732424319f,
    -1.65849328f, 1.1120435f, -0.9326726198f, -3.273501873f,
    -2.093625069f, -1.189541459f, -0.03586224839f, -2.403898478f});

  const wbc_deploy::WboObservationModel model(
    WBO_TEST_MODEL_PATH, kJointNames, kWboJointNames, 3, "left");
  const Eigen::Quaternionf base_quat_w(
    0.6274532676f, -0.04307145998f, 0.08942643553f, -0.7723019719f);
  const Eigen::Vector3f base_omega_b(
    0.6510412442f, 0.3230841143f, -0.6403120325f);
  const auto result = model.evaluate(q, qdot, base_quat_w, base_omega_b);

  if (!near(
        result.angular_velocity_b,
        Eigen::Vector3f(-0.05624898794f, 0.1582310332f, -0.5935026982f),
        2.0e-5f)) {
    return 1;
  }
  if (!near(
        result.projected_gravity,
        Eigen::Vector3f(0.01796070204f, 0.1862145861f, -0.9823449192f),
        2.0e-5f)) {
    return 2;
  }
  auto invalid_q = q;
  invalid_q[0] = std::numeric_limits<float>::quiet_NaN();
  bool rejected_nonfinite = false;
  try { model.evaluate(invalid_q, qdot, base_quat_w, base_omega_b); }
  catch (const std::runtime_error&) { rejected_nonfinite = true; }
  if (!rejected_nonfinite) {
    std::cerr << "WBO accepted nonfinite joint data\n";
    return 3;
  }
  bool rejected_quaternion = false;
  try { model.evaluate(q, qdot, Eigen::Quaternionf(0, 0, 0, 0), base_omega_b); }
  catch (const std::runtime_error&) { rejected_quaternion = true; }
  if (!rejected_quaternion) {
    std::cerr << "WBO accepted a zero IMU quaternion\n";
    return 4;
  }
  return 0;
}
