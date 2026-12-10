#pragma once

#include "FSM/FSMState.h"
#include "MotionClipLibrary.h"
#include "WbcMotionLoader.h"
#include "isaaclab/envs/manager_based_rl_env.h"
#include "pd_torque_clip.h"
#include "deploy_safety.h"
#include "nominal_stand_handoff.h"

#include <unitree/idl/ros2/String_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <atomic>
#include <deque>

namespace wbc_deploy { class SuperMimicPolicy; }

class State_WbcTracking : public FSMState
{
public:
    State_WbcTracking(int state_mode, std::string state_string);
    ~State_WbcTracking();

    void enter();
    void run();
    void exit();
    bool canEnterFrom(const std::string& source) override;
    bool canExitTo(const std::string& target) override;
    int referenceFrame() const override { return telemetry_frame_.load(); }
    bool referenceFinished() const override { return telemetry_finished_.load(); }
    bool nominalStandConfirmed() const override { return telemetry_nominal_.load(); }
    std::vector<float> policyTargets() override {
        std::lock_guard<std::mutex> lock(command_mtx_); return command_targets_;
    }
    bool readyForShutdown() const override { return worker_finished_.load(); }
    bool policyCommandActive() override {
        std::lock_guard<std::mutex> lock(command_mtx_);
        return command_uses_policy_gains_;
    }

    static std::shared_ptr<WbcMotionLoader> motion;

private:
    void handleClipSwitch();
    bool isPlaybackFinished() const;
    float currentPlaybackTime() const;
    void syncPlaybackEndToMotion();
    void applyMotionLoader(bool reset_env);
    void beginClipPlayback();
    void pauseClipPlayback(float frozen_time);
    void enterClipSelectMode(float frozen_time);
    void publishYawReference();
    void checkTerminalState();
    void checkInitialPose();
    void checkTrackingEntry(double now);
    bool standingHandoffPending() const;

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::unique_ptr<wbc_deploy::SuperMimicPolicy> supermimic_policy_;
    std::unique_ptr<MotionClipLibrary> clip_library_;
    std::thread policy_thread;
    std::atomic<bool> policy_thread_running{false};
    std::atomic<bool> worker_finished_{true};
    std::atomic<int> requested_transition_{0};
    std::array<float, 2> time_range_;

    bool robot_is_up_ = true;
    bool awaiting_clip_select_ = false;
    bool auto_play_on_entry_ = false;
    bool clip_playback_active_ = false;
    float frozen_playback_time_ = 0.0f;
    bool playback_finished_ = false;
    bool was_playback_finished_ = false;
    std::uint64_t yaw_reference_sequence_ = 0;
    std::uint64_t yaw_reference_revision_ = 1;

    using YawReferenceMessage = std_msgs::msg::dds_::String_;
    std::unique_ptr<unitree::robot::ChannelPublisher<YawReferenceMessage>>
        yaw_reference_publisher_;

    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_next_fn_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_prev_fn_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_play_fn_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_getup_fn_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_liedown_fn_;
    wbc_deploy::PdTorqueClipConfig pd_torque_clip_;
    std::mutex tracking_mtx_;
    std::mutex command_mtx_;
    std::vector<float> command_targets_;
    std::vector<float> selection_hold_targets_;
    std::vector<float> selection_hold_stiffness_;
    std::vector<float> selection_hold_damping_;
    bool command_uses_policy_gains_ = false;
    std::string worker_error_;
    double last_command_time_ = 0.0;
    double policy_started_time_ = 0.0;
    std::deque<unitree::common::UnitreeJoystick> joystick_events_;
    std::unique_ptr<unitree::common::UnitreeJoystick> policy_joystick_;
    wbc_deploy::SafetyConfig safety_cfg_;
    std::string end_state_;
    double terminal_started_ = 0.0;
    double terminal_stable_since_ = 0.0;
    double terminal_hold_s_ = 0.5;
    double terminal_timeout_s_ = 3.0;
    bool prepare_tracking_entry_ = false;
    bool direct_entry_ = false;
    bool terminal_wait_for_stand_ = false;
    double terminal_wait_logged_ = 0.0;
    double terminal_settle_max_s_ = 0.0;
    int approach_frames_ = 0;
    bool check_after_approach_ = false;
    double entry_deadline_ = 0.0;
    double entry_steady_since_ = 0.0;
    double entry_last_sample_ = 0.0;
    double entry_last_log_ = 0.0;
    int entry_steady_samples_ = 0;
    float initial_pose_tolerance_ = 0.6f;
    double entry_blend_s_ = 0.0;
    bool terminal_reference_stationary_ = false;
    std::function<bool(const unitree::common::UnitreeJoystick&)> clip_stop_fn_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> deadman_fn_;
    float max_reference_tilt_error_ = 0.9f;
    double tilt_error_started_ = 0.0;
    bool entry_buttons_blocked_ = true;
    bool nominal_lifecycle_ = false;
    bool nominal_handoff_logged_ = false;
    wbc_deploy::NominalStandHandoff nominal_handoff_;
    std::atomic<int> telemetry_frame_{0};
    std::atomic<bool> telemetry_finished_{false},telemetry_nominal_{false};
};


REGISTER_FSM(State_WbcTracking)
