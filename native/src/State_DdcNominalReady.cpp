#include "State_DdcNominalReady.h"
#include "ddc_stand_prepare.h"
#include "standing_playlist.h"
#include <algorithm>

namespace {
constexpr double gain_ramp_s = 1.;
constexpr double max_reference_speed_rad_s = .35;
constexpr float max_target_lead_rad = .15f;

float smoothStep(double fraction) {
    const float u = static_cast<float>(std::clamp(fraction, 0., 1.));
    return u * u * (3.f - 2.f * u);
}
}

State_DdcNominalReady::State_DdcNominalReady(int mode, std::string name)
    : State_HolosomaLoco(mode, name,
        param::config["FSM"][name]["standing_policy_dir"].as<std::string>(), true),
      prepare_from_current_pose_(param::config["FSM"][name]["prepare_from_current_pose"].as<bool>(false)),
      prepare_reference_(name == "TrackingPrepare"),
      prepare_return_(param::config["FSM"][name]["prepare_return"].as<bool>(false)),
      hold_nominal_(param::config["FSM"][name]["hold_nominal_until_manual_start"].as<bool>(false)),
      preparation_pose_(prepare_reference_
        ? (wbc_deploy::standingPlaylist().entries.empty()
           ? param::config["FSM"][name]["reference_pose"].as<std::vector<float>>()
           : wbc_deploy::standingPlaylist().current().pose)
        : standingPolicy().nominal()),
      preparation_kp_(hold_nominal_ ? param::config["FSM"][name]["kp"].as<std::vector<float>>()
                                    : standingPolicy().stiffness()),
      preparation_kd_(hold_nominal_ ? param::config["FSM"][name]["kd"].as<std::vector<float>>()
                                    : standingPolicy().damping()) {
    if (name == "HolosomaLoco" && !wbc_deploy::standingPlaylist().entries.empty())
        select_next_ = compileJoystickTransition("RT + right");
    if (prepare_reference_) {
        preparation_deadman_ = compileJoystickExpr(
            param::config["FSM"]["Wbc_Tracking"]["deadman"].as<std::string>(""));
        registered_checks.emplace_back([this] { return reference_ready_; },
                                      FSMStringMap.right.at("Wbc_Tracking"));
    }
}

bool State_DdcNominalReady::canEnterFrom(const std::string& source) {
    prepare_on_entry_=false;
    forced_tracking_entry_=false;
    if (source == "Wbc_Tracking" && !prepare_reference_
        && param::config["FSM"][getStateString()]["accept_from_tracking"].as<bool>(false)) {
        // End of a clip: Holosoma takes over whatever the state; only its own
        // previous inference thread must have stopped.
        forced_tracking_entry_ = readyForShutdown();
        return forced_tracking_entry_;
    }
    if (hold_nominal_) {
        prepare_on_entry_ = source == "Passive" && readyForShutdown() &&
            wbc_deploy::ddcStandPreparationReady(readRobot(), preparation_pose_, standingSafety(), true);
        return prepare_on_entry_;
    }
    if (!prepare_reference_ &&
        param::config["FSM"][getStateString()]["direct_supported_entry"].as<bool>(false)) {
        // The standing actor observes the measured joint positions directly.
        // Keep the upright, stationary supported-entry envelope and hard joint
        // limits, without requiring proximity to the nominal joint pose.
        return readyForShutdown() && wbc_deploy::ddcStandPreparationReady(
            readRobot(), preparation_pose_, standingSafety(), true);
    }
    if (prepare_reference_) {
        if (source != "FixStand" && source != "HolosomaLoco") return false;
        const auto& playlist = wbc_deploy::standingPlaylist();
        if (!playlist.entries.empty()) preparation_pose_ = playlist.current().pose;
        if (preparation_deadman_ && !preparation_deadman_(lowstate->joystick)) return false;
    } else {
        if (State_HolosomaLoco::canEnterFrom(source)) return true;
        if (!(source == "Passive" && getStateString() == "FixStand") &&
            !(prepare_return_ && source == "Wbc_Tracking")) return false;
    }
    if (!readyForShutdown()) return false;
    prepare_on_entry_=wbc_deploy::ddcStandPreparationReady(
        readRobot(), preparation_pose_, standingSafety(), prepare_from_current_pose_, nullptr, !prepare_reference_);
    return prepare_on_entry_;
}

void State_DdcNominalReady::enter() {
    preparing_=false;
    reference_ready_=false;
    nominal_hold_ready_=false;
    if (!prepare_on_entry_) {
        if (!prepare_reference_ &&
            param::config["FSM"][getStateString()]["direct_supported_entry"].as<bool>(false)) {
            std::string reason;
            if (forced_tracking_entry_) {
                const auto data = readRobot();
                spdlog::info("{}: immediate takeover after tracking (tilt {:.3f} rad, gyro {:.2f} rad/s, dq_max {:.2f} rad/s)",
                    getStateString(), std::acos(std::clamp(-data.projected_gravity_b.z(), -1.f, 1.f)),
                    data.root_ang_vel_b.norm(), data.joint_vel.cwiseAbs().maxCoeff());
            } else if (!wbc_deploy::ddcStandPreparationReady(
                readRobot(), preparation_pose_, standingSafety(), true, &reason)) {
                throw std::runtime_error("Holosoma supported entry: " + reason);
            } else {
                spdlog::info("{}: direct Holosoma zero-speed entry", getStateString());
            }
        }
        State_HolosomaLoco::enter();
        return;
    }
    const auto data=readRobot();
    if (!wbc_deploy::ddcStandPreparationReady(data, preparation_pose_, standingSafety(), prepare_from_current_pose_, nullptr, !prepare_reference_))
        throw std::runtime_error("DDC suspended preparation pose changed before entry");
    initial_q_.assign(data.joint_pos.data(),data.joint_pos.data()+29);
    initial_target_.resize(29);
    initial_kp_.resize(29);
    initial_kd_.resize(29);
    preparation_duration_=2.;
    for (int i=0;i<29;++i) {
        const auto& cmd=lowcmd->msg_.motor_cmd()[i];
        initial_target_[i] = cmd.kp() > 0.f ? cmd.q() : initial_q_[i];
        initial_kp_[i]=cmd.kp();
        initial_kd_[i]=cmd.kd();
        if (prepare_from_current_pose_) {
            // Smoothstep peaks at 1.5 times the mean speed.
            const double distance = std::abs(preparation_pose_[i] - initial_q_[i]);
            preparation_duration_ = std::max(preparation_duration_, 1.5 * distance / max_reference_speed_rad_s);
        }
    }
    preparation_start_=wbc_deploy::monotonicSeconds();
    settled_since_=0.;
    preparing_=true;
    if (prepare_reference_) {
        const auto& playlist = wbc_deploy::standingPlaylist();
        if (!playlist.entries.empty()) spdlog::info("TrackingPrepare: selected reference {}", playlist.current().name);
        State_HolosomaLoco::enter();
    }
    spdlog::info("{}: supported pose preparation; retain hoist protection", getStateString());
}

bool State_DdcNominalReady::canExitTo(const std::string& target) {
    if (hold_nominal_) return target == "Passive" ||
        (target == "HolosomaLoco" && nominal_hold_ready_ &&
         wbc_deploy::holosomaTransitionReady(readRobot(), preparation_pose_, true, true, standingSafety().preparation_tilt_rad));
    if (preparing_) return target=="Passive" ||
        (prepare_reference_ && reference_ready_ && target=="Wbc_Tracking" &&
         (!preparation_deadman_ || preparation_deadman_(lowstate->joystick)));
    return State_HolosomaLoco::canExitTo(target);
}

bool State_DdcNominalReady::policyCommandActive() {
    return preparing_ || State_HolosomaLoco::policyCommandActive();
}

bool State_DdcNominalReady::nominalStandConfirmed() const {
    return !preparing_ && State_HolosomaLoco::nominalStandConfirmed();
}

void State_DdcNominalReady::run() {
    if (!preparing_) {
        State_HolosomaLoco::run();
        if (select_next_ && select_next_(lowstate->joystick) && nominalStandConfirmed()) {
            auto& playlist = wbc_deploy::standingPlaylist();
            playlist.next();
            spdlog::info("Selected clip [{}/{}] {}", playlist.selected + 1, playlist.entries.size(), playlist.current().name);
        }
        return;
    }
    if (prepare_reference_ && preparation_deadman_ && !preparation_deadman_(lowstate->joystick))
        throw std::runtime_error("Operator deadman button released during reference preparation");
    const auto data=readRobot();
    std::string reason;
    // Rates are checked once at entry. While the pose moves, contact transients
    // (placing the robot down, foot settling) are expected; keep tilt and joint limits.
    if (!wbc_deploy::ddcStandPreparationReady(data, preparation_pose_, standingSafety(),
                                              prepare_from_current_pose_, &reason, false))
        throw std::runtime_error("DDC supported preparation: " + reason);
    const double now=wbc_deploy::monotonicSeconds();
    const double elapsed=now-preparation_start_;
    // Establish PD support at the measured pose before moving the reference.
    const double ramp_s = hold_nominal_ ? .25 : gain_ramp_s;
    const double motion_elapsed = elapsed - (prepare_from_current_pose_ ? ramp_s : 0.);
    const float position_blend = smoothStep(motion_elapsed / preparation_duration_);
    const float gain_blend = prepare_from_current_pose_ ? smoothStep(elapsed / ramp_s) : position_blend;
    // The balance actor owns the support joints during reference preparation.
    // Transition the arms from its live targets into the clip start pose.
    if (prepare_reference_) State_HolosomaLoco::run();
    for (int i=prepare_reference_ ? 15 : 0;i<29;++i) {
        auto& cmd=lowcmd->msg_.motor_cmd()[i];
        const float target = initial_q_[i] + position_blend * (preparation_pose_[i] - initial_q_[i]);
        // A lagging joint should not accumulate a large PD error while the reference advances.
        if (prepare_from_current_pose_) {
            const float bounded = std::clamp(target, data.joint_pos[i] - max_target_lead_rad,
                                            data.joint_pos[i] + max_target_lead_rad);
            // Preserve outgoing support torque on the first preparation tick.
            if (prepare_reference_) {
                const float live = cmd.q();
                cmd.q() = live + position_blend * (bounded - live);
            } else {
                cmd.q() = initial_target_[i] + gain_blend * (bounded - initial_target_[i]);
            }
        } else {
            cmd.q() = target;
        }
        cmd.kp() = initial_kp_[i] + gain_blend * (preparation_kp_[i] - initial_kp_[i]);
        cmd.kd() = initial_kd_[i] + gain_blend * (preparation_kd_[i] - initial_kd_[i]);
        cmd.dq()=cmd.tau()=0.f;
    }
    // Only the arms follow this interpolation. The legs are balancing under
    // Holosoma, so a whole-body clip-pose convergence test cannot finish it.
    if (prepare_reference_) {
        if (!reference_ready_ && motion_elapsed >= preparation_duration_) {
            reference_ready_ = true;
            spdlog::info("TrackingPrepare: arm interpolation complete; starting tracking");
        }
        return;
    }
    const bool pose_ready = hold_nominal_
        ? wbc_deploy::holosomaTransitionReady(data, preparation_pose_, true, true, standingSafety().preparation_tilt_rad)
        : State_HolosomaLoco::canEnterFrom("Passive");
    if (motion_elapsed>=preparation_duration_ && pose_ready) {
        if (settled_since_==0.) settled_since_=now;
    } else {
        settled_since_=0.;
        nominal_hold_ready_=false;
    }
    if (settled_since_>0. && now-settled_since_>=.5) {
        if (hold_nominal_) {
            if (!nominal_hold_ready_)
                spdlog::info("FixStand: nominal position hold ready; press L2+Left to start Holosoma");
            nominal_hold_ready_=true;
            return;
        }
        preparing_=false;
        prepare_on_entry_=false;
        State_HolosomaLoco::enter();
        spdlog::info("{}: supported preparation complete; Holosoma entry guard passed", getStateString());
    } else if (!hold_nominal_ && motion_elapsed>=preparation_duration_ + 3.) {
        Eigen::Index joint;
        const auto target = Eigen::Map<const Eigen::VectorXf>(preparation_pose_.data(), 29);
        const float error = (data.joint_pos - target).cwiseAbs().maxCoeff(&joint);
        throw std::runtime_error(fmt::format("{} preparation did not settle: joint {} error {:.3f} rad",
                                             getStateString(), joint, error));
    }
}

void State_DdcNominalReady::exit() {
    preparing_=false;
    reference_ready_=false;
    prepare_on_entry_=false;
    State_HolosomaLoco::exit();
}
