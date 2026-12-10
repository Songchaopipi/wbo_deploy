#pragma once

#include <yaml-cpp/yaml.h>

#include <string>
#include <vector>

namespace wbc_deploy {

struct SafetyConfig
{
  float preparation_tilt_rad = .3f;
  double state_timeout_s = 0.10;
  double policy_timeout_s = 0.10;
  double policy_startup_timeout_s = 0.5;
  float max_joint_velocity = 35.0f;
  float max_base_angular_velocity = 20.0f;
  // G1 LowState: temperature[0] is casing, temperature[1] is winding.
  float max_casing_temperature = 85.0f;
  float max_winding_temperature = 120.0f;
  float max_target_velocity = 8.0f;
  float damping_kd = 3.0f;
  float joint_limit_margin = 0.15f;
  float terminal_joint_velocity = 0.5f;
  float terminal_anchor_linear_velocity = 0.15f;
  float terminal_anchor_angular_velocity = 0.3f;
  float stand_max_tilt = 0.35f;
  float stand_max_joint_velocity = 1.0f;
  float stand_max_joint_error = 0.5f;
  std::vector<float> joint_lower = {
    -2.5307f, -0.5236f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.5307f, -2.9671f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.618f, -0.52f, -0.52f,
    -3.0892f, -1.5882f, -2.618f, -1.0472f, -1.97222f, -1.61443f, -1.61443f,
    -3.0892f, -2.2515f, -2.618f, -1.0472f, -1.97222f, -1.61443f, -1.61443f};
  std::vector<float> joint_upper = {
    2.8798f, 2.9671f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.8798f, 0.5236f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.618f, 0.52f, 0.52f,
    2.6704f, 2.2515f, 2.618f, 2.0944f, 1.97222f, 1.61443f, 1.61443f,
    2.6704f, 1.5882f, 2.618f, 2.0944f, 1.97222f, 1.61443f, 1.61443f};
};

SafetyConfig loadSafetyConfig(const YAML::Node& safety_node);

class SafetySupervisor
{
public:
  explicit SafetySupervisor(SafetyConfig config = {});
  bool validateState(
    const std::vector<float>& position,
    const std::vector<float>& velocity,
    const std::vector<float>& gyroscope,
    const std::vector<float>& quaternion_wxyz,
    const std::vector<float>& temperature);
  void latch(const std::string& reason);
  void reset();
  bool latched() const;
  const std::string& reason() const;

private:
  SafetyConfig config_;
  std::string reason_;
};

class CommandFilter
{
public:
  explicit CommandFilter(SafetyConfig config = {});
  void reset(const std::vector<float>& measured_position);
  std::vector<float> filter(
    const std::vector<float>& target_position,
    const std::vector<float>& measured_position,
    const std::vector<float>& measured_velocity,
    const std::vector<float>& stiffness,
    const std::vector<float>& damping,
    double dt,
    const std::vector<float>& torque_limits = {},
    float torque_fraction = 1.0f);

private:
  SafetyConfig config_;
  std::vector<float> previous_position_;
};

bool ageIsFresh(double now_s, double sample_time_s, double timeout_s);

bool referenceIsStationary(
  const std::vector<float>& reference_velocity,
  const std::vector<float>& anchor_linear_velocity,
  const std::vector<float>& anchor_angular_velocity,
  const SafetyConfig& config = {});

bool canReturnToStand(
  const std::vector<float>& quaternion_wxyz,
  const std::vector<float>& actual_velocity,
  const std::vector<float>& actual_position,
  const std::vector<float>& stand_position,
  const SafetyConfig& config = {});

}  // namespace wbc_deploy
