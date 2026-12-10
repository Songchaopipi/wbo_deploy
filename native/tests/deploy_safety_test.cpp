#include "deploy_safety.h"
#include "pd_torque_clip.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message)
{
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireThrows(const std::function<void()>& operation, const char* message)
{
  bool threw = false;
  try {
    operation();
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, message);
}

void requireThrowsContaining(
  const std::function<void()>& operation,
  const std::vector<std::string>& fragments,
  const char* message)
{
  try {
    operation();
  } catch (const std::exception& error) {
    const std::string text = error.what();
    for (const auto& fragment : fragments) {
      if (text.find(fragment) == std::string::npos) {
        throw std::runtime_error(message);
      }
    }
    return;
  }
  throw std::runtime_error(message);
}

}  // namespace

int main()
{
  try {
    YAML::Node torque_state;
    torque_state["pd_torque_clipping"]["enabled"] = true;
    torque_state["pd_torque_clipping"]["fraction"] = 1.0f;
    torque_state["pd_torque_clipping"]["joint_max_torque"] = std::vector<float>(29, 25.0f);
    const auto original_torque_state = YAML::Dump(torque_state);
    wbc_deploy::load_pd_torque_clip_config(torque_state, 29);
    require(YAML::Dump(torque_state) == original_torque_state,
      "Reading torque parameters mutated the controller YAML");
    require(wbc_deploy::load_pd_torque_clip_config(torque_state, 29).enabled,
      "Repeated torque parameter reads failed");
    const std::vector<float> zero(29, 0.0f);
    const std::vector<float> gyro(3, 0.0f);
    const std::vector<float> upright = {1.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> temperature(29, 35.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    const auto split_config = wbc_deploy::loadSafetyConfig(YAML::Load(
      "max_casing_temperature: 85\nmax_winding_temperature: 120"));
    wbc_deploy::SafetySupervisor split_supervisor(split_config);
    std::vector<float> split_temperature(58, 35.0f);
    split_temperature[0] = 39.0f;
    split_temperature[1] = 81.0f;
    require(split_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "winding temperature incorrectly used casing/legacy limit");
    split_temperature[0] = 85.0f;
    split_temperature[1] = 120.0f;
    require(split_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "temperature equal to channel threshold rejected");
    split_temperature[0] = 86.0f;
    split_temperature[1] = 119.0f;
    require(!split_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "hotter winding channel masked casing violation");
    require(split_supervisor.reason().find("channel=casing") != std::string::npos
      && split_supervisor.reason().find("limit=85") != std::string::npos,
      "casing violation used wrong channel or limit");
    split_supervisor.reset();
    split_temperature.assign(58, 35.0f);
    split_temperature[57] = 121.0f;
    require(!split_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "winding overtemperature accepted");
    require(split_supervisor.reason().find("motor=28") != std::string::npos
      && split_supervisor.reason().find("channel=winding") != std::string::npos
      && split_supervisor.reason().find("limit=120") != std::string::npos,
      "winding violation used wrong motor, channel or limit");
    split_supervisor.reset();
    split_temperature[57] = nan;
    require(!split_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "non-finite raw temperature accepted");
    split_supervisor.reset();
    auto combined_temperature = temperature;
    combined_temperature[0] = 86.0f;
    require(!split_supervisor.validateState(zero, zero, gyro, upright, combined_temperature),
      "legacy combined temperature did not use stricter channel limit");
    split_supervisor.reset();
    require(split_supervisor.validateState(zero, zero, gyro, upright, temperature),
      "temperature fault could not be explicitly reset");
    wbc_deploy::SafetySupervisor default_supervisor;
    split_temperature.assign(58, 35.0f);
    split_temperature[1] = 81.0f;
    require(default_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "default temperature limits did not distinguish casing/winding");
    wbc_deploy::SafetySupervisor mixed_supervisor(wbc_deploy::loadSafetyConfig(YAML::Load(
      "max_temperature: 80\nmax_winding_temperature: 120")));
    require(mixed_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "explicit winding limit did not override legacy limit");
    split_temperature[0] = 81.0f;
    require(!mixed_supervisor.validateState(zero, zero, gyro, upright, split_temperature),
      "legacy casing limit was not preserved");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("max_casing_temperature: 0")); },
      "invalid casing temperature limit accepted");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("max_winding_temperature: .nan")); },
      "invalid winding temperature limit accepted");

    wbc_deploy::SafetySupervisor supervisor(
      wbc_deploy::loadSafetyConfig(YAML::Load("max_temperature: 80")));
    require(supervisor.validateState(zero, zero, gyro, upright, temperature), "valid state rejected");
    auto invalid_position = zero;
    invalid_position[3] = nan;
    require(!supervisor.validateState(invalid_position, zero, gyro, upright, temperature), "NaN state accepted");
    require(supervisor.latched(), "state fault was not latched");
    const auto first_reason = supervisor.reason();
    supervisor.latch("later fault");
    require(supervisor.reason() == first_reason, "first fault reason was overwritten");
    require(!supervisor.validateState(zero, zero, gyro, upright, temperature), "fault reset itself");
    supervisor.reset();
    require(supervisor.validateState(zero, zero, gyro, upright, temperature), "explicit reset failed");
    require(!supervisor.validateState({0.0f}, zero, gyro, upright, temperature), "state shape mismatch accepted");
    supervisor.reset();
    require(!supervisor.validateState(zero, zero, gyro, {0.0f, 0.0f, 0.0f, 0.0f}, temperature), "zero quaternion accepted");
    supervisor.reset();
    require(supervisor.validateState(zero, zero, gyro, {0.0f, 1.0f, 0.0f, 0.0f}, temperature), "valid inverted task pose rejected globally");
    auto fast = zero;
    fast[0] = 36.0f;
    require(!supervisor.validateState(zero, fast, gyro, upright, temperature), "excess joint speed accepted");
    supervisor.reset();
    auto outside_range = zero;
    outside_range[5] = 0.5f;
    require(supervisor.validateState(outside_range, zero, gyro, upright, temperature), "measured joint beyond hard range must not stop (targets are clamped instead)");
    supervisor.reset();
    auto hot = temperature;
    hot[2] = 81.0f;
    require(!supervisor.validateState(zero, zero, gyro, upright, hot), "overtemperature accepted");
    require(supervisor.reason().find("motor=2") != std::string::npos,
      "temperature fault omitted motor index");
    require(supervisor.reason().find("left_hip_yaw_joint") != std::string::npos,
      "temperature fault omitted joint name");
    require(supervisor.reason().find("81") != std::string::npos
      && supervisor.reason().find("limit=80") != std::string::npos,
      "temperature fault omitted reading or threshold");
    supervisor.reset();
    std::vector<float> paired_temperature(58, 35.0f);
    paired_temperature[57] = 81.0f;
    require(!supervisor.validateState(zero, zero, gyro, upright, paired_temperature),
      "second temperature channel overtemperature accepted");
    require(supervisor.reason().find("motor=28") != std::string::npos
      && supervisor.reason().find("right_wrist_yaw_joint") != std::string::npos,
      "paired temperature motor mapping wrong");
    require(supervisor.reason().find("T0=35") != std::string::npos
      && supervisor.reason().find("T1=81") != std::string::npos,
      "temperature fault omitted raw channels");
    supervisor.reset();
    paired_temperature[57] = 80.0f;
    require(supervisor.validateState(zero, zero, gyro, upright, paired_temperature),
      "temperature equal to threshold changed existing safety behavior");
    supervisor.reset();
    require(!supervisor.validateState(zero, zero, {15.0f, 15.0f, 0.0f}, upright, temperature), "angular speed norm violation accepted");

    wbc_deploy::CommandFilter filter;
    const std::vector<float> stiffness(29, 20.0f);
    const std::vector<float> damping(29, 1.0f);
    const std::vector<float> torque_limits(29, 100.0f);
    auto target = zero;
    target[0] = 1.0f;
    requireThrows([&] { filter.filter(target, zero, zero, stiffness, damping, 0.01); }, "uninitialized filter accepted");
    filter.reset(zero);
    auto output = filter.filter(target, zero, zero, stiffness, damping, 0.01);
    require(std::abs(output[0] - 0.08f) < 1.0e-6f, "target slew cap wrong");
    output = filter.filter(target, zero, zero, stiffness, damping, 0.01);
    require(std::abs(output[0] - 0.16f) < 1.0e-6f, "target slew history wrong");
    filter.reset(zero);
    output = filter.filter(target, zero, zero, stiffness, damping, 0.01,
      std::vector<float>(29, 0.5f), 0.8f);
    require(std::abs(output[0] - 0.02f) < 1.0e-6f, "PD torque intersection wrong");
    require(std::abs(20.0f * output[0]) <= 0.4f + 1.0e-6f, "torque cap violated");
    auto extreme = zero;
    extreme[5] = 10.0f;
    filter.reset(zero);
    output = filter.filter(extreme, zero, zero, stiffness, damping, 1.0);
    require(std::abs(output[5] - wbc_deploy::SafetyConfig{}.joint_upper[5]) < 1.0e-6f, "absolute joint limit violated");
    filter.reset(zero);
    auto moved = zero;
    moved[0] = 1.0f;
    output = filter.filter(zero, moved, zero, stiffness, damping, 0.001,
      std::vector<float>(29, 0.1f));
    require(std::abs(output[0] - 0.995f) < 1.0e-5f,
      "torque-safe virtual PD target did not take priority over target slew");
    require(std::abs(stiffness[0] * (output[0] - moved[0])) <= 0.1f + 1.0e-5f,
      "slew conflict allowed PD torque above the hard cap");
    auto hard_edge = zero;
    auto fast_at_hard_edge = zero;
    hard_edge[0] = wbc_deploy::SafetyConfig{}.joint_upper[0];
    fast_at_hard_edge[0] = 35.0f;
    filter.reset(hard_edge);
    // Disjoint hard-limit/torque bounds: no stop; hold the nearest hard limit.
    output = filter.filter(hard_edge, hard_edge, fast_at_hard_edge,
      stiffness, damping, 0.001, std::vector<float>(29, 0.1f));
    require(std::abs(output[0] - hard_edge[0]) < 1.0e-6f,
      "hard-limit/torque conflict must clamp to the hard limit instead of stopping");
    filter.reset(zero);
    output = filter.filter(target, zero, zero, stiffness, damping, 0.01);
    require(std::abs(output[0] - 0.08f) < 1.0e-6f, "failed filter mutated previous command");
    requireThrows([&] { filter.filter({0.0f}, zero, zero, stiffness, damping, 0.01); }, "command shape mismatch accepted");
    requireThrows([&] { filter.filter(invalid_position, zero, zero, stiffness, damping, 0.01); }, "NaN target accepted");
    requireThrows([&] { filter.filter(target, zero, zero, stiffness, damping, nan); }, "NaN dt accepted");
    requireThrows([&] { filter.filter(target, zero, zero, stiffness, damping, 0.0); }, "zero dt accepted");
    requireThrows([&] { filter.filter(target, zero, zero, stiffness, damping, 0.01, torque_limits, nan); }, "NaN torque fraction accepted");
    auto measured_velocity = zero;
    measured_velocity[0] = 1.0f;
    requireThrows([&] { filter.filter(zero, zero, measured_velocity, zero, damping, 0.01,
      std::vector<float>(29, 0.1f)); }, "uncontrollable damping torque accepted");

    require(wbc_deploy::ageIsFresh(1.0, 0.95, 0.1), "fresh sample rejected");
    require(!wbc_deploy::ageIsFresh(1.0, 0.8, 0.1), "stale sample accepted");
    require(!wbc_deploy::ageIsFresh(1.0, 1.1, 0.1), "future sample accepted");
    require(!wbc_deploy::ageIsFresh(1.0, nan, 0.1), "NaN timestamp accepted");
    require(!wbc_deploy::ageIsFresh(1.0, 0.99, -1.0), "invalid timeout accepted");
    require(wbc_deploy::referenceIsStationary(zero, gyro, gyro), "stationary reference rejected");
    require(!wbc_deploy::referenceIsStationary(measured_velocity, gyro, gyro), "moving reference joint accepted");
    require(!wbc_deploy::referenceIsStationary(zero, {0.2f, 0.0f, 0.0f}, gyro), "moving reference anchor accepted");
    require(!wbc_deploy::referenceIsStationary(zero, gyro, {0.0f, 0.0f, 0.4f}), "rotating reference anchor accepted");
    require(!wbc_deploy::referenceIsStationary(zero, {nan, 0.0f, 0.0f}, gyro), "NaN terminal reference accepted");
    require(wbc_deploy::canReturnToStand(upright, zero, zero, zero), "standing terminal state rejected");
    require(!wbc_deploy::canReturnToStand({0.0f, 1.0f, 0.0f, 0.0f}, zero, zero, zero), "inverted terminal state allowed to stand");
    require(!wbc_deploy::canReturnToStand(upright, fast, zero, zero), "fast terminal state allowed to stand");
    require(!wbc_deploy::canReturnToStand(upright, zero, moved, zero), "distant terminal pose allowed to stand");
    require(!wbc_deploy::canReturnToStand(upright, zero, zero, invalid_position), "NaN stand target accepted");

    require(wbc_deploy::loadSafetyConfig(YAML::Node{}).joint_lower.size() == 29, "default config invalid");
    const auto loaded = wbc_deploy::loadSafetyConfig(YAML::Load("state_timeout_s: 0.2\nmax_target_velocity: 4.0"));
    require(loaded.state_timeout_s == 0.2 && loaded.max_target_velocity == 4.0f, "config overrides ignored");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("max_target_velocity: .nan")); }, "NaN safety config accepted");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("state_timeout_s: 0")); }, "zero safety timeout accepted");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("joint_lower: [0, 1]")); }, "incorrect limit count accepted");
    requireThrows([] { wbc_deploy::loadSafetyConfig(YAML::Load("[1, 2]")); }, "non-mapping safety config accepted");
    auto bad_config = wbc_deploy::SafetyConfig{};
    bad_config.joint_lower[0] = bad_config.joint_upper[0];
    requireThrows([&] { wbc_deploy::CommandFilter invalid(bad_config); }, "invalid hard range accepted");
    std::cout << "deploy safety checks passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
