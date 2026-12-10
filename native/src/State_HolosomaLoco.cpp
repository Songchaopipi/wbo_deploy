#include "State_HolosomaLoco.h"
#include <algorithm>
#include <chrono>

State_HolosomaLoco::State_HolosomaLoco(int state, std::string name,
                                     std::filesystem::path policy_dir, bool standing_only)
    : FSMState(state, name), policy_(param::resolve_path_under_proj(
        policy_dir.empty() ? std::filesystem::path(
            param::config["FSM"][name]["policy_dir"].as<std::string>()) : policy_dir)),
      safety_(wbc_deploy::loadSafetyConfig(param::config["safety"])),
      standing_only_(standing_only) {}

State_HolosomaLoco::~State_HolosomaLoco() {
    exit();
    if (worker_.joinable()) worker_.join();
}

isaaclab::ArticulationData State_HolosomaLoco::readRobot() const {
    isaaclab::ArticulationData data;
    data.joint_pos.resize(29);
    data.joint_vel.resize(29);
    std::lock_guard<std::mutex> lock(lowstate->mutex_);
    const auto& state = lowstate->msg_;
    for (int i = 0; i < 29; ++i) {
        data.joint_pos[i] = state.motor_state()[i].q();
        data.joint_vel[i] = state.motor_state()[i].dq();
    }
    const auto& quat = state.imu_state().quaternion();
    data.root_quat_w = Eigen::Quaternionf(quat[0], quat[1], quat[2], quat[3]);
    if (!data.root_quat_w.coeffs().allFinite() || data.root_quat_w.norm() < 1e-6f)
        throw std::runtime_error("Invalid Holosoma IMU quaternion");
    data.root_quat_w.normalize();
    data.projected_gravity_b = data.root_quat_w.conjugate() * data.GRAVITY_VEC_W;
    for (int i = 0; i < 3; ++i) data.root_ang_vel_b[i] = state.imu_state().gyroscope()[i];
    return data;
}

bool State_HolosomaLoco::canEnterFrom(const std::string&) {
    return finished_.load() && wbc_deploy::holosomaTransitionReady(readRobot(), policy_.nominal(), false, true, safety_.preparation_tilt_rad);
}

bool State_HolosomaLoco::canExitTo(const std::string& target) {
    if (target != "Wbc_Tracking" && target != "TrackingPrepare") return true;
    const auto data = readRobot();
    const auto poses = param::config["FSM"]["FixStand"]["qs"];
    const auto tracking_nominal = poses[poses.size() - 1].as<std::vector<float>>();
    std::lock_guard<std::mutex> lock(mutex_);
    if (!error_.empty()) throw std::runtime_error(error_);
    if (updated_ != 0 && !wbc_deploy::ageIsFresh(wbc_deploy::monotonicSeconds(), updated_, safety_.policy_timeout_s))
        throw std::runtime_error("Holosoma policy command watchdog expired during handover");
    const bool reference_preparation = target == "TrackingPrepare";
    return updated_ > 0 && stand_ready_.load()
        && !walking_ && std::all_of(command_.begin(), command_.end(),
        [](float v) { return std::abs(v) < .01f; })
        && wbc_deploy::holosomaTransitionReady(data, policy_.nominal(), true, !reference_preparation, safety_.preparation_tilt_rad)
        && wbc_deploy::holosomaTransitionReady(data, tracking_nominal, false, !reference_preparation, safety_.preparation_tilt_rad);
}

void State_HolosomaLoco::enter() {
    if (!finished_.load()) throw std::runtime_error("Holosoma previous inference still busy");
    if (worker_.joinable()) worker_.join();
    entry_q_.resize(29);
    entry_kp_.resize(29);
    entry_kd_.resize(29);
    const auto measured = readRobot();
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        cold_sim_start_ = standing_only_ && param::simulation_reference_start
                          && lowstate->msg_.tick() == 0;
    }
    for (int i = 0; i < 29; ++i) {
        const auto& cmd = lowcmd->msg_.motor_cmd()[i];
        entry_q_[i] = cmd.kp() > 0.f ? cmd.q() : measured.joint_pos[i];
        entry_kp_[i] = cmd.kp();
        entry_kd_[i] = cmd.kd();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        target_.clear();
        axes_ = command_ = {};
        walking_ = false;
        stand_ready_ = false;
        error_.clear();
        updated_ = 0;
        started_ = wbc_deploy::monotonicSeconds();
    }
    entry_blend_s_ = param::config["FSM"][getStateString()]["entry_blend_s"].as<double>(.5);
    if (!(entry_blend_s_ > 0.) || entry_blend_s_ > 2.) throw std::runtime_error("Invalid Holosoma entry_blend_s");
    // After a tracked clip: walk out of the clip's final velocity instead of
    // freezing the gait. The command starts at the reference end velocity
    // (clamped), decays linearly to a small floor, and the gait clock runs for
    // entry_step_s; then the zero-speed stand resumes.
    entry_step_s_ = 0.;
    {
        auto& hint = wbc_deploy::handoffHint();
        const double step_s = param::config["FSM"][getStateString()]["entry_step_s"].as<double>(0.);
        if (!std::isfinite(step_s) || step_s < 0. || step_s > 5.) throw std::runtime_error("Invalid Holosoma entry_step_s");
        if (hint.valid.exchange(false) && step_s > 0.) {
            const auto cap = param::config["FSM"][getStateString()]["entry_step_cap"].as<std::vector<float>>(
                std::vector<float>{.8f, .4f, .8f});
            entry_step_command_ = {std::clamp(hint.vx.load(), -cap.at(0), cap.at(0)),
                                   std::clamp(hint.vy.load(), -cap.at(1), cap.at(1)),
                                   std::clamp(hint.wz.load(), -cap.at(2), cap.at(2))};
            entry_step_s_ = step_s;
            spdlog::info("Holosoma: stepping exit for {:.1f}s from reference velocity ({:.2f}, {:.2f}, {:.2f})",
                         step_s, entry_step_command_[0], entry_step_command_[1], entry_step_command_[2]);
        }
    }
    toggle_walk_ = compileJoystickTransition("RT + right");
    running_ = true;
    finished_ = false;
    const auto transitions = param::config["FSM"][getStateString()]["transitions"];
    const bool leads_to_reference = transitions && transitions["TrackingPrepare"];
    worker_ = std::thread([this, leads_to_reference] {
        using clock = std::chrono::steady_clock;
        auto next = clock::now();
        try {
            policy_.reset();
            wbc_deploy::HolosomaCommand command;
            double settled_since = 0.;
            while (running_) {
                const auto data = readRobot();
                if (-data.projected_gravity_b.z() < std::cos(.8f))
                    throw std::runtime_error("Holosoma pelvis tilt limit exceeded");
                std::array<float, 3> axes;
                bool walking;
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    axes = axes_;
                    walking = walking_;
                }
                auto velocity = command.update(axes, walking, .02f);
                if (entry_step_s_ > 0.) {
                    const double t = wbc_deploy::monotonicSeconds() - started_;
                    if (t < entry_step_s_) {
                        const float decay = static_cast<float>(1. - t / entry_step_s_);
                        for (size_t i = 0; i < 3; ++i) velocity[i] = entry_step_command_[i] * decay;
                        // Keep the gait clock running: a zero command freezes it.
                        if (std::hypot(velocity[0], velocity[1]) < .05f && std::abs(velocity[2]) < .05f)
                            velocity[0] = .05f;
                    }
                }
                const auto targets = policy_.step(data, velocity);
                const double now = wbc_deploy::monotonicSeconds();
                const bool stationary = !walking && std::all_of(velocity.begin(), velocity.end(),
                    [](float value) { return std::abs(value) < .01f; })
                    && wbc_deploy::holosomaTransitionReady(data, policy_.nominal(), true, !leads_to_reference, safety_.preparation_tilt_rad);
                if (!stationary) settled_since = 0.;
                else if (settled_since == 0.) settled_since = now;
                const bool ready = settled_since > 0. && now - settled_since >= .5;
                const bool was_ready = stand_ready_.exchange(ready);
                if (standing_only_ && ready && !was_ready && getStateString() != "TrackingPrepare")
                    spdlog::info("{}: zero-speed stand settled; fresh R2+A permits guarded tracking entry (operator controls hoist)",
                                 getStateString());
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    target_ = targets;
                    command_ = velocity;
                    updated_ = wbc_deploy::monotonicSeconds();
                }
                next += std::chrono::milliseconds(20);
                std::this_thread::sleep_until(next);
                if (next < clock::now() - std::chrono::milliseconds(20)) next = clock::now();
            }
        } catch (const std::exception& error) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = error.what();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_ = "Unknown Holosoma inference error";
        }
        running_ = false;
        finished_ = true;
    });
    spdlog::info("Holosoma PPO: standing (zero command). {}",
        standing_only_ ? "Zero-speed standing only; walking disabled."
                       : "R2+Right toggles limited walking; R2+A returns to Tracking after standing still");
}

void State_HolosomaLoco::exit() {
    // Never wait for inference on the 1 kHz emergency-stop path.
    running_ = false;
}

bool State_HolosomaLoco::policyCommandActive() {
    std::lock_guard<std::mutex> lock(mutex_);
    return !target_.empty();
}

void State_HolosomaLoco::run() {
    auto& joy = lowstate->joystick;
    const double now = wbc_deploy::monotonicSeconds();
    std::vector<float> targets;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!standing_only_ && toggle_walk_(joy)) {
            walking_ = !walking_;
            spdlog::info("Holosoma mode: {}", walking_ ? "limited walking" : "standing (decelerating to zero)");
        }
        axes_ = {joy.ly(), -joy.lx(), -joy.rx()};
        if (!error_.empty()) throw std::runtime_error(error_);
        if (updated_ == 0) {
            if (now - started_ > safety_.policy_startup_timeout_s)
                throw std::runtime_error("Holosoma policy startup deadline exceeded");
            return;
        }
        if (!wbc_deploy::ageIsFresh(now, updated_, safety_.policy_timeout_s))
            throw std::runtime_error("Holosoma policy command watchdog expired");
        targets = target_;
    }
    // A nominal-start loopback plant has no external support when released.
    // Its first command must already bear weight. Normal live handoffs blend.
    const float alpha = cold_sim_start_
        ? 1.f : static_cast<float>(std::clamp((now - started_) / entry_blend_s_, 0., 1.));
    for (int i = 0; i < 29; ++i) {
        auto& cmd = lowcmd->msg_.motor_cmd()[i];
        cmd.q() = entry_q_[i] + alpha * (targets[i] - entry_q_[i]);
        cmd.kp() = entry_kp_[i] + alpha * (policy_.stiffness()[i] - entry_kp_[i]);
        cmd.kd() = entry_kd_[i] + alpha * (policy_.damping()[i] - entry_kd_[i]);
        cmd.dq() = 0;
        cmd.tau() = 0;
    }
}
