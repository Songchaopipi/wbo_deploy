#include "deploy_safety.h"
#include "g1_motor_names.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace wbc_deploy {
namespace {

constexpr size_t kJointCount = 29;

bool finiteValues(const std::vector<float>& values, size_t count)
{
  return values.size() == count
    && std::all_of(values.begin(), values.end(), [](float value) {
      return std::isfinite(value);
    });
}

double squaredNorm(const std::vector<float>& values)
{
  double result = 0.0;
  for (const float value : values) {
    result += static_cast<double>(value) * value;
  }
  return result;
}

bool validQuaternion(const std::vector<float>& quaternion)
{
  if (!finiteValues(quaternion, 4)) {
    return false;
  }
  const double norm_squared = squaredNorm(quaternion);
  return norm_squared >= 0.64 && norm_squared <= 1.44;
}

void requirePositive(double value, const char* name)
{
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::runtime_error(std::string("safety.") + name + " must be finite and positive");
  }
}

void validateConfig(const SafetyConfig& config)
{
  requirePositive(config.state_timeout_s, "state_timeout_s");
  requirePositive(config.policy_timeout_s, "policy_timeout_s");
  requirePositive(config.policy_startup_timeout_s, "policy_startup_timeout_s");
  requirePositive(config.max_joint_velocity, "max_joint_velocity");
  requirePositive(config.max_base_angular_velocity, "max_base_angular_velocity");
  requirePositive(config.max_casing_temperature, "max_casing_temperature");
  requirePositive(config.max_winding_temperature, "max_winding_temperature");
  requirePositive(config.max_target_velocity, "max_target_velocity");
  requirePositive(config.damping_kd, "damping_kd");
  requirePositive(config.terminal_joint_velocity, "terminal_joint_velocity");
  requirePositive(config.terminal_anchor_linear_velocity, "terminal_anchor_linear_velocity");
  requirePositive(config.terminal_anchor_angular_velocity, "terminal_anchor_angular_velocity");
  requirePositive(config.stand_max_tilt, "stand_max_tilt");
  requirePositive(config.stand_max_joint_velocity, "stand_max_joint_velocity");
  requirePositive(config.stand_max_joint_error, "stand_max_joint_error");
  if (!std::isfinite(config.joint_limit_margin) || config.joint_limit_margin < 0.0f) {
    throw std::runtime_error("safety.joint_limit_margin must be finite and nonnegative");
  }
  if (config.stand_max_tilt > 3.14159265358979323846) {
    throw std::runtime_error("safety.stand_max_tilt must not exceed pi");
  }
  if (!finiteValues(config.joint_lower, kJointCount)
      || !finiteValues(config.joint_upper, kJointCount)) {
    throw std::runtime_error("safety joint limits must contain 29 finite values in SDK order");
  }
  for (size_t index = 0; index < kJointCount; ++index) {
    if (config.joint_lower[index] >= config.joint_upper[index]) {
      throw std::runtime_error("safety joint lower limit must be less than upper limit");
    }
  }
}

void requireJointValues(const std::vector<float>& values, const char* name)
{
  if (!finiteValues(values, kJointCount)) {
    throw std::runtime_error(std::string(name) + " must contain 29 finite values in SDK order");
  }
}

template <typename Value>
void loadValue(const YAML::Node& node, const char* key, Value& value)
{
  if (node[key]) {
    value = node[key].as<Value>();
  }
}

}  // namespace

SafetyConfig loadSafetyConfig(const YAML::Node& safety_node)
{
  SafetyConfig config;
  if (safety_node.IsDefined() && !safety_node.IsNull()) {
    if (!safety_node.IsMap()) {
      throw std::runtime_error("safety must be a YAML mapping");
    }
    loadValue(safety_node, "preparation_tilt_rad", config.preparation_tilt_rad);
    requirePositive(config.preparation_tilt_rad, "preparation_tilt_rad");
    if (config.preparation_tilt_rad > 3.1415927f) throw std::runtime_error("Invalid preparation tilt");
    loadValue(safety_node, "state_timeout_s", config.state_timeout_s);
    loadValue(safety_node, "policy_timeout_s", config.policy_timeout_s);
    loadValue(safety_node, "policy_startup_timeout_s", config.policy_startup_timeout_s);
    loadValue(safety_node, "max_joint_velocity", config.max_joint_velocity);
    loadValue(safety_node, "max_base_angular_velocity", config.max_base_angular_velocity);
    if (safety_node["max_temperature"]) {
      const auto legacy_limit = safety_node["max_temperature"].as<float>();
      requirePositive(legacy_limit, "max_temperature");
      config.max_casing_temperature = legacy_limit;
      config.max_winding_temperature = legacy_limit;
    }
    loadValue(safety_node, "max_casing_temperature", config.max_casing_temperature);
    loadValue(safety_node, "max_winding_temperature", config.max_winding_temperature);
    loadValue(safety_node, "max_target_velocity", config.max_target_velocity);
    loadValue(safety_node, "damping_kd", config.damping_kd);
    loadValue(safety_node, "joint_limit_margin", config.joint_limit_margin);
    loadValue(safety_node, "terminal_joint_velocity", config.terminal_joint_velocity);
    loadValue(safety_node, "terminal_anchor_linear_velocity", config.terminal_anchor_linear_velocity);
    loadValue(safety_node, "terminal_anchor_angular_velocity", config.terminal_anchor_angular_velocity);
    loadValue(safety_node, "stand_max_tilt", config.stand_max_tilt);
    loadValue(safety_node, "stand_max_joint_velocity", config.stand_max_joint_velocity);
    loadValue(safety_node, "stand_max_joint_error", config.stand_max_joint_error);
    loadValue(safety_node, "joint_lower", config.joint_lower);
    loadValue(safety_node, "joint_upper", config.joint_upper);
  }
  validateConfig(config);
  return config;
}

SafetySupervisor::SafetySupervisor(SafetyConfig config)
: config_(std::move(config))
{
  validateConfig(config_);
}

bool SafetySupervisor::validateState(
  const std::vector<float>& position,
  const std::vector<float>& velocity,
  const std::vector<float>& gyroscope,
  const std::vector<float>& quaternion_wxyz,
  const std::vector<float>& temperature)
{
  if (latched()) {
    return false;
  }
  if (!finiteValues(position, kJointCount) || !finiteValues(velocity, kJointCount)
      || !finiteValues(gyroscope, 3)
      || !(finiteValues(temperature, kJointCount)
        || finiteValues(temperature, 2 * kJointCount))) {
    latch("state contains non-finite values or mismatched shapes");
    return false;
  }
  if (!validQuaternion(quaternion_wxyz)) {
    latch("invalid IMU quaternion or quaternion norm");
    return false;
  }
  for (size_t index = 0; index < kJointCount; ++index) {
    if (position[index] < config_.joint_lower[index] - config_.joint_limit_margin
        || position[index] > config_.joint_upper[index] + config_.joint_limit_margin) {
      std::ostringstream reason;
      reason << "joint position outside hard range at motor " << index
             << " joint=" << kG1MotorNames[index] << " measured=" << position[index]
             << " rad, velocity=" << velocity[index] << " rad/s, range=["
             << config_.joint_lower[index] << ", " << config_.joint_upper[index]
             << "] rad, margin=" << config_.joint_limit_margin << " rad";
      latch(reason.str());
      return false;
    }
    if (std::abs(velocity[index]) > config_.max_joint_velocity) {
      latch("joint velocity limit exceeded at motor " + std::to_string(index));
      return false;
    }
  }
  if (squaredNorm(gyroscope) > static_cast<double>(config_.max_base_angular_velocity)
      * config_.max_base_angular_velocity) {
    latch("base angular velocity limit exceeded");
    return false;
  }
  const bool paired = temperature.size() == 2 * kJointCount;
  for (size_t motor = 0; motor < kJointCount; ++motor) {
    const float casing = paired ? temperature[2 * motor] : temperature[motor];
    const float winding = paired ? temperature[2 * motor + 1] : temperature[motor];
    if (casing <= config_.max_casing_temperature
        && winding <= config_.max_winding_temperature) continue;
    const bool casing_fault = casing > config_.max_casing_temperature;
    const float limit = paired
      ? (casing_fault ? config_.max_casing_temperature : config_.max_winding_temperature)
      : std::min(config_.max_casing_temperature, config_.max_winding_temperature);
    std::ostringstream reason;
    reason << "motor temperature limit exceeded: motor=" << motor
           << " joint=" << kG1MotorNames[motor]
           << " channel=" << (paired ? (casing_fault ? "casing" : "winding") : "combined");
    if (paired) {
      reason << " T0=" << casing << " T1=" << winding;
    } else {
      reason << " Tmax=" << temperature[motor];
    }
    reason << " C limit=" << limit << " C";
    latch(reason.str());
    return false;
  }
  return true;
}

void SafetySupervisor::latch(const std::string& reason)
{
  if (reason_.empty()) {
    reason_ = reason.empty() ? "unspecified safety fault" : reason;
  }
}

void SafetySupervisor::reset()
{
  reason_.clear();
}

bool SafetySupervisor::latched() const
{
  return !reason_.empty();
}

const std::string& SafetySupervisor::reason() const
{
  return reason_;
}

CommandFilter::CommandFilter(SafetyConfig config)
: config_(std::move(config))
{
  validateConfig(config_);
}

void CommandFilter::reset(const std::vector<float>& measured_position)
{
  requireJointValues(measured_position, "measured_position");
  for (size_t index = 0; index < kJointCount; ++index) {
    if (measured_position[index] < config_.joint_lower[index] - config_.joint_limit_margin
        || measured_position[index] > config_.joint_upper[index] + config_.joint_limit_margin) {
      throw std::runtime_error("cannot reset command filter outside hard joint ranges");
    }
  }
  previous_position_ = measured_position;
}

std::vector<float> CommandFilter::filter(
  const std::vector<float>& target_position,
  const std::vector<float>& measured_position,
  const std::vector<float>& measured_velocity,
  const std::vector<float>& stiffness,
  const std::vector<float>& damping,
  double dt,
  const std::vector<float>& torque_limits,
  float torque_fraction)
{
  requireJointValues(target_position, "target_position");
  requireJointValues(measured_position, "measured_position");
  requireJointValues(measured_velocity, "measured_velocity");
  requireJointValues(stiffness, "stiffness");
  requireJointValues(damping, "damping");
  requireJointValues(previous_position_, "command filter requires reset(measured_position)");
  requirePositive(dt, "command_dt");
  if (!std::isfinite(torque_fraction) || torque_fraction <= 0.0f || torque_fraction > 1.0f) {
    throw std::runtime_error("torque_fraction must be finite and in (0, 1]");
  }
  if (!torque_limits.empty()) {
    requireJointValues(torque_limits, "torque_limits");
  }
  std::vector<float> filtered(kJointCount);
  const double max_change = config_.max_target_velocity * dt;
  for (size_t index = 0; index < kJointCount; ++index) {
    if (stiffness[index] < 0.0f || damping[index] < 0.0f) {
      throw std::runtime_error("command stiffness and damping must be nonnegative");
    }
    const double hard_lower = config_.joint_lower[index];
    const double hard_upper = config_.joint_upper[index];
    const double slew_lower = std::max(hard_lower, previous_position_[index] - max_change);
    const double slew_upper = std::min(hard_upper, previous_position_[index] + max_change);
    double torque_lower = -std::numeric_limits<double>::infinity();
    double torque_upper = std::numeric_limits<double>::infinity();
    if (!torque_limits.empty()) {
      requirePositive(torque_limits[index], "torque_limits");
      const double torque_cap = static_cast<double>(torque_limits[index]) * torque_fraction;
      const double damping_torque = static_cast<double>(damping[index]) * measured_velocity[index];
      if (stiffness[index] > 0.0f) {
        torque_lower = measured_position[index]
          + (damping_torque - torque_cap) / stiffness[index];
        torque_upper = measured_position[index]
          + (damping_torque + torque_cap) / stiffness[index];
      } else if (std::abs(damping_torque) > torque_cap) {
        throw std::runtime_error("damping torque exceeds limit with zero stiffness");
      }
    }
    // q_des is a virtual PD setpoint, not a physical joint trajectory. Apply
    // the ordinary target-slew guard first, then project that result onto the
    // hard joint/PD-torque feasible interval. If damping alone makes the two
    // soft/hard intervals disjoint, torque safety takes priority; this is the
    // position-command equivalent of the training actuator's direct torque
    // clip. Only a true hard-joint/torque conflict is infeasible.
    const double feasible_lower = std::max(hard_lower, torque_lower);
    const double feasible_upper = std::min(hard_upper, torque_upper);
    if (feasible_lower > feasible_upper) {
      std::ostringstream message;
      message << "infeasible joint hard-limit and PD torque bounds at motor " << index
        << ": target=" << target_position[index]
        << " previous=" << previous_position_[index]
        << " measured=" << measured_position[index]
        << " velocity=" << measured_velocity[index]
        << " kp=" << stiffness[index]
        << " kd=" << damping[index]
        << " dt=" << dt
        << " slew=[" << slew_lower << ',' << slew_upper << ']'
        << " torque=[" << torque_lower << ',' << torque_upper << ']'
        << " hard=[" << hard_lower << ',' << hard_upper << ']'
        << " intersection=[" << feasible_lower << ',' << feasible_upper << ']';
      throw std::runtime_error(message.str());
    }
    const double slew_guarded = std::clamp(
      static_cast<double>(target_position[index]), slew_lower, slew_upper);
    filtered[index] = static_cast<float>(std::clamp(
      slew_guarded, feasible_lower, feasible_upper));
    if (!std::isfinite(filtered[index])) {
      throw std::runtime_error("command filter produced non-finite output");
    }
  }
  previous_position_ = filtered;
  return filtered;
}

bool ageIsFresh(double now_s, double sample_time_s, double timeout_s)
{
  return std::isfinite(now_s) && std::isfinite(sample_time_s) && std::isfinite(timeout_s)
    && now_s >= 0.0 && sample_time_s >= 0.0 && timeout_s > 0.0
    && now_s >= sample_time_s && now_s - sample_time_s <= timeout_s;
}

bool referenceIsStationary(
  const std::vector<float>& reference_velocity,
  const std::vector<float>& anchor_linear_velocity,
  const std::vector<float>& anchor_angular_velocity,
  const SafetyConfig& config)
{
  validateConfig(config);
  if (!finiteValues(reference_velocity, kJointCount)
      || !finiteValues(anchor_linear_velocity, 3)
      || !finiteValues(anchor_angular_velocity, 3)) {
    return false;
  }
  return std::all_of(reference_velocity.begin(), reference_velocity.end(), [&](float value) {
      return std::abs(value) <= config.terminal_joint_velocity;
    })
    && squaredNorm(anchor_linear_velocity)
      <= static_cast<double>(config.terminal_anchor_linear_velocity)
        * config.terminal_anchor_linear_velocity
    && squaredNorm(anchor_angular_velocity)
      <= static_cast<double>(config.terminal_anchor_angular_velocity)
        * config.terminal_anchor_angular_velocity;
}

bool canReturnToStand(
  const std::vector<float>& quaternion_wxyz,
  const std::vector<float>& actual_velocity,
  const std::vector<float>& actual_position,
  const std::vector<float>& stand_position,
  const SafetyConfig& config)
{
  validateConfig(config);
  if (!validQuaternion(quaternion_wxyz) || !finiteValues(actual_velocity, kJointCount)
      || !finiteValues(actual_position, kJointCount)
      || !finiteValues(stand_position, kJointCount)) {
    return false;
  }
  const double horizontal_quat_squared = static_cast<double>(quaternion_wxyz[1])
    * quaternion_wxyz[1] + static_cast<double>(quaternion_wxyz[2]) * quaternion_wxyz[2];
  const double gravity_alignment = 1.0 - 2.0 * horizontal_quat_squared / squaredNorm(quaternion_wxyz);
  if (std::acos(std::clamp(gravity_alignment, -1.0, 1.0)) > config.stand_max_tilt) {
    return false;
  }
  for (size_t index = 0; index < kJointCount; ++index) {
    if (std::abs(actual_velocity[index]) > config.stand_max_joint_velocity
        || std::abs(actual_position[index] - stand_position[index]) > config.stand_max_joint_error
        || stand_position[index] < config.joint_lower[index]
        || stand_position[index] > config.joint_upper[index]) {
      return false;
    }
  }
  return true;
}

}  // namespace wbc_deploy
