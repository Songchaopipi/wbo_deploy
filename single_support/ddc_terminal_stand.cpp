// Extra FSM states linked only into the single-support 24k executable.
#include "State_DdcNominalReady.h"
#include "State_WbcTracking.h"
#include "ddc_observation.h"

namespace {
// CtrlFSM queries the source and then the destination on the same servo thread.
// A manual return before the final reference must retain the ordinary pose guard.
thread_local bool finished_ddc_reference = false;

class State_DdcTracking24k : public State_WbcTracking {
public:
    using State_WbcTracking::State_WbcTracking;

    bool canExitTo(const std::string& target) override {
        finished_ddc_reference = false;
        if (!State_WbcTracking::canExitTo(target)) return false;
        if (target == "HolosomaLoco" && referenceFinished() &&
            referenceFrame() == motion->num_frames - 1) {
            const auto dq = motion->terminal_joint_vel();
            const auto linear = motion->terminal_anchor_lin_vel_w();
            const auto angular = motion->terminal_anchor_ang_vel_w();
            if (!wbc_deploy::referenceIsStationary({dq.data(), dq.data() + dq.size()},
                    {linear.x(), linear.y(), linear.z()}, {angular.x(), angular.y(), angular.z()},
                    safety_)) return false;
            finished_ddc_reference = true;
        }
        return true;
    }

private:
    const wbc_deploy::SafetyConfig safety_ = wbc_deploy::loadSafetyConfig(param::config["safety"]);
};

class State_DdcTerminalStand : public State_HolosomaLoco {
public:
    State_DdcTerminalStand(int mode, const std::string& name)
        : State_HolosomaLoco(mode, name, {}, true),
          support_(YAML::LoadFile((param::resolve_policy_dir(
              param::config["FSM"]["Wbc_Tracking"]["policy_dir"].as<std::string>())
              / "params/fk.json").string())) {}

    bool canEnterFrom(const std::string& source) override {
        if (source != "Wbc_Tracking") return false;
        if (!finished_ddc_reference) return State_HolosomaLoco::canEnterFrom(source);
        return readyForShutdown() && returnPoseReady();
    }

    void enter() override {
        if (finished_ddc_reference && !returnPoseReady())
            throw std::runtime_error("DDC support or posture changed before standing handoff");
        State_HolosomaLoco::enter();
    }

    // The outgoing tracking state has already supplied a fresh guarded PD command.
    // Retain it until the first standing inference, including on loopback.
    bool policyCommandActive() override { return true; }

private:
    bool returnPoseReady() const {
        const auto data = readRobot();
        const auto& safety = standingSafety();
        const auto& nominal = standingPolicy().nominal();
        if (!data.joint_pos.allFinite() || !data.joint_vel.allFinite() ||
            !data.root_ang_vel_b.allFinite() || !data.projected_gravity_b.allFinite() ||
            data.joint_vel.cwiseAbs().maxCoeff() >= safety.stand_max_joint_velocity ||
            data.root_ang_vel_b.norm() >= safety.terminal_anchor_angular_velocity ||
            -data.projected_gravity_b.z() <= std::cos(safety.stand_max_tilt)) return false;
        constexpr int left_shoulder_yaw = 17;  // G1 SDK motor order
        for (int i = 0; i < 29; ++i) {
            const float q = data.joint_pos[i];
            if (q < safety.joint_lower[i] || q > safety.joint_upper[i]) return false;
            if (i != left_shoulder_yaw && std::abs(q - nominal[i]) >= .6f) return false;
        }
        return support_.bilateralSupportEstimate(data);
    }
    wbc_deploy::DdcObservation support_;
};

REGISTER_FSM(State_DdcTracking24k)
REGISTER_FSM(State_DdcTerminalStand)
}
