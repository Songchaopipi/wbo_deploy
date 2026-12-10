#pragma once

#include "FSM/FSMState.h"
#include "deploy_safety.h"
#include "holosoma_policy.h"
#include <atomic>
#include <mutex>
#include <thread>

class State_HolosomaLoco : public FSMState {
public:
    State_HolosomaLoco(int state, std::string name,
                      std::filesystem::path policy_dir = {}, bool standing_only = false);
    ~State_HolosomaLoco();
    void enter() override;
    void run() override;
    void exit() override;
    bool readyForShutdown() const override { return finished_.load(); }
    bool policyCommandActive() override;
    bool canEnterFrom(const std::string&) override;
    bool canExitTo(const std::string& target) override;
    bool nominalStandConfirmed() const override { return stand_ready_.load(); }
protected:
    isaaclab::ArticulationData readRobot() const;
    const wbc_deploy::HolosomaPolicy& standingPolicy() const { return policy_; }
    const wbc_deploy::SafetyConfig& standingSafety() const { return safety_; }
private:
    wbc_deploy::HolosomaPolicy policy_;
    wbc_deploy::SafetyConfig safety_;
    std::thread worker_;
    std::atomic<bool> running_{false}, finished_{true};
    std::atomic<bool> stand_ready_{false};
    std::mutex mutex_;
    std::array<float, 3> axes_{}, command_{};
    std::vector<float> target_, entry_q_, entry_kp_, entry_kd_;
    bool walking_ = false;
    bool standing_only_ = false;
    bool cold_sim_start_ = false;
    double started_ = 0, updated_ = 0;
    double entry_blend_s_ = .5;
    double entry_step_s_ = 0.;
    std::array<float, 3> entry_step_command_{};
    std::string error_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> toggle_walk_;
};

REGISTER_FSM(State_HolosomaLoco)
