#include "holosoma_policy.h"
#include "bundle_integrity.h"
#include "g1_motor_names.h"
#include "isaaclab/algorithms/algorithms.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace wbc_deploy {
namespace {
constexpr double pi = 3.14159265358979323846;

void validateData(const isaaclab::ArticulationData& data) {
    if (data.joint_pos.size() != 29 || data.joint_vel.size() != 29
        || !data.joint_pos.allFinite() || !data.joint_vel.allFinite()
        || !data.root_ang_vel_b.allFinite() || !data.projected_gravity_b.allFinite()
        || std::abs(data.projected_gravity_b.norm() - 1.f) > .01f) {
        throw std::runtime_error("Invalid Holosoma robot state");
    }
}
}

HolosomaFeatures::HolosomaFeatures(std::vector<float> nominal) : nominal_(std::move(nominal)) {
    if (nominal_.size() != 29 || !std::all_of(nominal_.begin(), nominal_.end(),
        [](float v) { return std::isfinite(v); })) throw std::runtime_error("Invalid Holosoma nominal pose");
    reset();
}

void HolosomaFeatures::reset() {
    action_.assign(29, 0);
    phase_ = {0, pi};
    standing_ = false;
}

std::vector<float> HolosomaFeatures::build(const isaaclab::ArticulationData& data,
                                         const std::array<float, 3>& command) {
    validateData(data);
    for (float value : command) if (!std::isfinite(value)) throw std::runtime_error("Invalid Holosoma command");
    for (double& phase : phase_) phase = std::fmod(phase + 2 * pi * .02 + pi, 2 * pi) - pi;
    if (std::hypot(command[0], command[1]) < .01f && std::abs(command[2]) < .01f) {
        phase_ = {pi, pi};
        standing_ = true;
    } else if (standing_) {
        phase_ = {0, pi};
        standing_ = false;
    }
    // Holosoma sorts term names alphabetically, irrespective of YAML list order.
    std::vector<float> obs = action_;
    for (float value : data.root_ang_vel_b) obs.push_back(value * .25f);
    obs.insert(obs.end(), {command[2], command[0], command[1]});
    for (double phase : phase_) obs.push_back(static_cast<float>(std::cos(phase)));
    for (size_t i = 0; i < 29; ++i) obs.push_back(data.joint_pos[i] - nominal_[i]);
    for (float value : data.joint_vel) obs.push_back(value * .05f);
    for (float value : data.projected_gravity_b) obs.push_back(value);
    for (double phase : phase_) obs.push_back(static_cast<float>(std::sin(phase)));
    return obs;
}

void HolosomaFeatures::acceptAction(const std::vector<float>& action) {
    if (action.size() != 29 || !std::all_of(action.begin(), action.end(),
        [](float v) { return std::isfinite(v); })) throw std::runtime_error("Invalid Holosoma action");
    for (size_t i = 0; i < 29; ++i) action_[i] = std::clamp(action[i], -100.f, 100.f);
}

HandoffHint& handoffHint() {
    static HandoffHint hint;
    return hint;
}

std::array<float, 3> HolosomaCommand::update(const std::array<float, 3>& axes, bool walking, float dt) {
    if (!std::isfinite(dt) || dt <= 0 || dt > .1f) throw std::runtime_error("Invalid command timestep");
    constexpr std::array<float, 3> limits{.3f, .2f, .4f}, acceleration{.5f, .5f, .8f};
    for (size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(axes[i])) throw std::runtime_error("Non-finite joystick axis");
        const float axis = std::clamp(axes[i], -1.f, 1.f);
        const float target = walking && std::abs(axis) > .1f
            ? std::copysign((std::abs(axis) - .1f) / .9f, axis) * limits[i] : 0.f;
        value_[i] += std::clamp(target - value_[i], -acceleration[i] * dt, acceleration[i] * dt);
    }
    return value_;
}

bool holosomaTransitionReady(const isaaclab::ArticulationData& data,
                            const std::vector<float>& nominal, bool strict, bool check_motion_rates, float preparation_tilt_rad) {
    try { validateData(data); } catch (...) { return false; }
    if (nominal.size() != 29) return false;
    const auto pose = Eigen::Map<const Eigen::VectorXf>(nominal.data(), 29);
    return pose.allFinite() && (data.joint_pos - pose).cwiseAbs().maxCoeff() < (strict ? .35f : .6f)
        && (!check_motion_rates || (data.joint_vel.cwiseAbs().maxCoeff() < (strict ? 1.f : 3.f)
            && data.root_ang_vel_b.norm() < (strict ? .4f : 1.f)))
        && -data.projected_gravity_b.z() > std::cos(strict ? preparation_tilt_rad : std::max(.5f, preparation_tilt_rad));
}

HolosomaPolicy::HolosomaPolicy(const std::filesystem::path& directory) {
    const auto cfg = YAML::LoadFile((directory / "policy.yaml").string());
    const auto names = cfg["joint_names"].as<std::vector<std::string>>();
    if (names != std::vector<std::string>(kG1MotorNames.begin(), kG1MotorNames.end()))
        throw std::runtime_error("Holosoma joint order does not match SDK");
    if (cfg["step_dt"].as<double>() != .02 || cfg["action_scale"].as<double>() != .25
        || cfg["action_clip"].as<double>() != 100 || cfg["phase_period"].as<double>() != 1)
        throw std::runtime_error("Holosoma observation/action contract was changed");
    const auto model_name = cfg["model"].as<std::string>();
    if (model_name != "policy.onnx" || sha256File(directory / model_name) != cfg["sha256"].as<std::string>())
        throw std::runtime_error("Holosoma ONNX checksum mismatch");
    nominal_ = cfg["default_joint_pos"].as<std::vector<float>>();
    kp_ = cfg["stiffness"].as<std::vector<float>>();
    kd_ = cfg["damping"].as<std::vector<float>>();
    for (const auto* gains : {&kp_, &kd_}) {
        if (gains->size() != 29 || !std::all_of(gains->begin(), gains->end(),
            [](float v) { return std::isfinite(v) && v >= 0; })) throw std::runtime_error("Invalid Holosoma gains");
    }
    features_ = std::make_unique<HolosomaFeatures>(nominal_);
    runner_ = std::make_unique<isaaclab::OrtRunner>((directory / model_name).string(),
        cfg["input_name"].as<std::string>(), cfg["output_name"].as<std::string>());
}

HolosomaPolicy::~HolosomaPolicy() = default;

std::vector<float> HolosomaPolicy::step(const isaaclab::ArticulationData& data,
                                      const std::array<float, 3>& command) {
    features_->acceptAction(runner_->act({{"actor_obs", features_->build(data, command)}}));
    std::vector<float> target = nominal_;
    for (size_t i = 0; i < 29; ++i) target[i] += .25f * features_->action()[i];
    return target;
}

}  // namespace wbc_deploy
