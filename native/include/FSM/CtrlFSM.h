// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <unitree/common/thread/recurrent_thread.hpp>
#include "BaseState.h"
#include "FSMState.h"
#include "deploy_safety.h"
#include "pd_torque_clip.h"
#include "joystick_expr.h"
#include "simulation_start_sequence.h"
#include "simulation_clock_start.h"
#include <atomic>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

class CtrlFSM
{
public:
    CtrlFSM(std::shared_ptr<BaseState> initstate)
    {
        // Initialize FSM states
        states.push_back(std::move(initstate));

    }

    CtrlFSM(YAML::Node cfg)
    {
        auto fsms = cfg["_"]; // enabled FSMs

        // register FSM string map; used for state transition
        for (auto it = fsms.begin(); it != fsms.end(); ++it)
        {
            std::string fsm_name = it->first.as<std::string>();
            int id = it->second["id"].as<int>();
            FSMStringMap.insert({id, fsm_name});
        }

        // Initialize FSM states
        for (auto it = fsms.begin(); it != fsms.end(); ++it)
        {
            std::string fsm_name = it->first.as<std::string>();
            int id = it->second["id"].as<int>();
            std::string fsm_type = it->second["type"] ? it->second["type"].as<std::string>() : fsm_name;
            auto fsm_class = getFsmMap().find("State_" + fsm_type);
            if (fsm_class == getFsmMap().end()) {
                throw std::runtime_error("FSM: Unknown FSM type " + fsm_type);
            }
            auto state_instance = fsm_class->second(id, fsm_name);
            add(state_instance);
        }
    }

    void start() 
    {
        if(const char* path=std::getenv("WBC_DDC_CONTROLLER_CSV")) {
            trace_.open(path);if(!trace_)throw std::runtime_error("Cannot open DDC controller telemetry");
            trace_<<"wall_time_s,lowstate_tick,reference_frame,mode,reference_finished,stand_confirmed,filter_max_delta,filter_hit_count,command_time_s";
            for(const char* name:{"q","dq","raw_target","executed_target"})
                for(int i=0;i<29;++i)trace_<<','<<name<<'_'<<i;
            trace_<<",quat_w,quat_x,quat_y,quat_z,gyro_x,gyro_y,gyro_z\n";
        }
        safety_config_ = wbc_deploy::loadSafetyConfig(param::config["safety"]);
        initial_clock_.arm(param::simulation_reference_start
            && (param::config["FSM"]["Wbc_Tracking"]["nominal_lifecycle"].as<bool>(false)
                || param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt") == "supermimic_tracking"),
            wbc_deploy::monotonicSeconds(),safety_config_.policy_startup_timeout_s);
        supervisor_ = std::make_unique<wbc_deploy::SafetySupervisor>(safety_config_);
        command_filter_ = std::make_unique<wbc_deploy::CommandFilter>(safety_config_);
        torque_config_ = wbc_deploy::load_pd_torque_clip_config(
            param::config["FSM"]["Wbc_Tracking"], 29);
        wbc_deploy::validate_safety_torque_config(torque_config_, 29);
        emergency_ = compileJoystickExpr("LT + B");
        require_tick_progress_ = param::config["safety"]["require_tick_progress"].as<bool>(true);
        // DDC simulation validates the same guarded target path as hardware.
        // Other imported backends retain their original reference-start behavior.
        simulation_target_passthrough_ = param::simulation_reference_start
            && param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt") != "ddc"
            && !param::config["FSM"]["_"]["TrackingPrepare"];
        // Start From State_Passive
        currentState = states[0];
        while (!FSMState::lowcmd->trylock()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        try {
        readSensor();
        if (!supervisor_->validateState(sensor_q_, sensor_dq_, sensor_gyro_, sensor_quat_, sensor_temperature_)) {
            throw std::runtime_error("Invalid startup robot state: " + supervisor_->reason());
        }
        expected_machine_mode_ = sensor_machine_mode_;
        currentState->enter();
        writeDamping();
        command_filter_->reset(sensor_q_);
        FSMState::lowcmd->unlockAndPublish();
        } catch (...) {
            FSMState::lowcmd->unlock();
            throw;
        }

        fsm_thread_ = std::make_shared<unitree::common::RecurrentThread>(
            "FSM", 0, this->dt * 1e6, &CtrlFSM::run_, this);
        spdlog::info("FSM: Start {}", currentState->getStateString());
    }

    void add(std::shared_ptr<BaseState> state)
    {
        for(auto & s : states)
        {
            if(s->isState(state->getState()))
            {
                spdlog::error("FSM: State_{} already exists", state->getStateString());
                std::exit(0);
            }
        }

        states.push_back(std::move(state));
    }
    
    ~CtrlFSM()
    {
        stop();
        states.clear();
    }

    void requestShutdown() { shutdown_requested_.store(true); }
    void requestSimulationStart()
    {
        if (!param::simulation_reference_start) {
            throw std::runtime_error("Automatic FSM entry requires explicit loopback simulation mode");
        }
        simulation_start_requested_.store(true);
    }

    bool readyForShutdown() const
    {
        return std::all_of(states.begin(), states.end(),
            [](const auto& state) { return state->readyForShutdown(); });
    }

    void stop()
    {
        fsm_thread_.reset();
        if (currentState) currentState->exit();
    }

    std::vector<std::shared_ptr<BaseState>> states;
private:
    const double dt = 0.001;
    bool joystick_seen_ = false;
    std::uint32_t last_joystick_signature_ = 0;
    double last_blocked_warning_ = 0.0;
    SimulationStartSequence simulation_start_;
    bool simulation_target_passthrough_ = false;
    bool simulation_tracking_started_ = false;
    double holosoma_entered_ = 0.;
    std::atomic<bool> simulation_start_requested_{false};
    SimulationClockStart initial_clock_;

    void run_()
    {
        if (!FSMState::lowcmd->trylock()) return;
        try {
        currentState->pre_run();
        if (param::joystick_debug) {
            const auto& joy = FSMState::lowstate->joystick;
            std::uint16_t raw_buttons;
            {
                std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
                const auto& raw = FSMState::lowstate->msg_.wireless_remote();
                raw_buttons = static_cast<std::uint16_t>(raw[2]) |
                    (static_cast<std::uint16_t>(raw[3]) << 8);
            }
            const std::uint32_t signature = raw_buttons |
                (static_cast<std::uint32_t>(joy.LT.pressed) << 16) |
                (static_cast<std::uint32_t>(joy.RT.pressed) << 17);
            if (!joystick_seen_ || signature != last_joystick_signature_) {
                spdlog::info("Remote raw=0x{:04x} L2={} Up={} R1={} R2={} A={} B={}",
                    raw_buttons, joy.LT.pressed, joy.up.pressed, joy.RB.pressed,
                    joy.RT.pressed, joy.A.pressed, joy.B.pressed);
                joystick_seen_ = true;
                last_joystick_signature_ = signature;
            }
        }
        readSensor();
        const double now = wbc_deploy::monotonicSeconds();
        const bool crc_fresh = wbc_deploy::ageIsFresh(now, sensor_valid_time_, safety_config_.state_timeout_s);
        const auto state_name=currentState->getStateString();
        // The loopback plant is paused until the first active standing
        // command. Hardware always uses the regular advancing-clock guard.
        const bool startup_handshake=initial_clock_.allow(sensor_tick_,now,crc_fresh,
            state_name=="Passive" || state_name=="FixStand"
            || (param::simulation_reference_start && state_name=="Wbc_Tracking"));
        const bool state_fresh = crc_fresh
            && (!require_tick_progress_ || wbc_deploy::ageIsFresh(
                now, sensor_progress_time_, safety_config_.state_timeout_s) || startup_handshake);
        wbc_deploy::SafetySupervisor sensor_check(safety_config_);
        const bool healthy_sensor = state_fresh
            && sensor_check.validateState(sensor_q_, sensor_dq_, sensor_gyro_, sensor_quat_, sensor_temperature_);
        const bool mode_matches = sensor_machine_mode_ == expected_machine_mode_ && sensor_mode_pr_ == 0;
        const bool healthy = healthy_sensor && mode_matches;
        if (!mode_matches) supervisor_->latch("Robot machine or ankle mode changed during control");
        if (!healthy_sensor && !supervisor_->latched()) {
            supervisor_->latch(state_fresh ? sensor_check.reason() : fmt::format(
                "LowState CRC/tick/freshness watchdog expired: tick={} valid_age_ms={:.2f} progress_age_ms={:.2f} timeout_ms={:.2f}",
                sensor_tick_, (now - sensor_valid_time_) * 1000.,
                (now - sensor_progress_time_) * 1000., safety_config_.state_timeout_s * 1000.));
        }
        if (shutdown_requested_.load()) supervisor_->latch("Process shutdown requested");
        if (emergency_(FSMState::lowstate->joystick)) supervisor_->latch("Operator damping stop");
        if (supervisor_->latched() && currentState->getStateString() != "Passive") {
            spdlog::error("Safety stop: {}", supervisor_->reason());
            changeState(FSMStringMap.right.at("Passive"));
        }
        int nextStateMode = 0;
        if (simulation_start_requested_.exchange(false))
            simulation_start_.arm(param::simulation_reference_start);
        for(int i(0); i<currentState->registered_checks.size(); i++)
        {
            if(currentState->registered_checks[i].first())
            {
                nextStateMode = currentState->registered_checks[i].second;
                break;
            }
        }

        if (simulation_start_.active()) {
            const auto stand_times = param::config["FSM"]["FixStand"]["ts"];
            const auto initial = param::config["simulation_initial_state"].as<std::string>(
                param::config["FSM"]["_"]["TrackingPrepare"] ? "TrackingPrepare" : "Wbc_Tracking");
            const auto automatic_state = simulation_start_.next(currentState->getStateString(), healthy,
                supervisor_->latched(), now, stand_times[stand_times.size() - 1].as<double>(),
                currentState->getStateString() != "FixStand" || currentState->canExitTo(initial));
            if (nextStateMode == 0 && !automatic_state.empty()) {
                const auto destination = automatic_state == "Wbc_Tracking" ? initial : automatic_state;
                nextStateMode = FSMStringMap.right.at(destination);
            }
        }
        // Loopback only: start tracking once after a settled Holosoma dwell, standing in for R2+A.
        const double track_after = param::config["simulation_track_after_holosoma_s"].as<double>(0.);
        if (param::simulation_reference_start && track_after > 0. && !simulation_tracking_started_
            && nextStateMode == 0 && currentState->getStateString() == "HolosomaLoco") {
            if (holosoma_entered_ == 0.) holosoma_entered_ = now;
            if (now - holosoma_entered_ >= track_after && currentState->canExitTo("Wbc_Tracking")) {
                simulation_tracking_started_ = true;
                nextStateMode = FSMStringMap.right.at("Wbc_Tracking");
            }
        }

        if (nextStateMode != 0 && !currentState->isState(nextStateMode)) {
            if (currentState->getStateString() == "Passive") {
                if (healthy && !shutdown_requested_.load() && !emergency_(FSMState::lowstate->joystick)) {
                    supervisor_->reset();
                    changeState(nextStateMode);
                } else if (now - last_blocked_warning_ >= 0.5) {
                    spdlog::warn("State transition blocked: fresh={} sensor_ok={} mode_pr={} machine={} expected={} CRC_errors={} reason={}",
                        state_fresh, healthy_sensor, sensor_mode_pr_, sensor_machine_mode_,
                        expected_machine_mode_, FSMState::lowstate->crcErrors(), supervisor_->reason());
                    last_blocked_warning_ = now;
                }
            } else if (!supervisor_->latched() || nextStateMode == FSMStringMap.right.at("Passive")) {
                changeState(nextStateMode);
            }
        }
        currentState->run();
        const bool tracking_sim_stand = param::simulation_reference_start
            && currentState->getStateString() == "FixStand"
            && param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt") == "supermimic_tracking";
        if (currentState->getStateString() == "Passive" ||
            (param::simulation_reference_start && !currentState->policyCommandActive() && !tracking_sim_stand)) {
            writeDamping();
            if (healthy) command_filter_->reset(sensor_q_);
        } else {
            std::vector<float> targets(29), stiffness(29), damping(29);
            for (size_t motor = 0; motor < 29; ++motor) {
                const auto& command = FSMState::lowcmd->msg_.motor_cmd()[motor];
                targets[motor] = command.q();
                stiffness[motor] = command.kp();
                damping[motor] = command.kd();
            }
            const double elapsed = last_publish_time_ == 0.0 ? dt : now - last_publish_time_;
            std::vector<float> filtered;
            if (simulation_target_passthrough_) {
                // Policy targets are virtual PD setpoints, not measured joint angles.
                // Reproduce the trained zero-order hold while retaining the torque cap.
                filtered = targets;
                auto torque_clip = torque_config_;
                torque_clip.enabled = true;
                wbc_deploy::clip_pd_torque_positions(filtered, sensor_q_, sensor_dq_,
                    stiffness, damping, torque_clip);
                command_filter_->reset(sensor_q_);
            } else {
                filtered = command_filter_->filter(targets, sensor_q_, sensor_dq_,
                    stiffness, damping, std::clamp(elapsed, 0.0001, 0.02),
                    torque_config_.joint_max_torque, torque_config_.fraction);
            }
            for (size_t motor = 0; motor < 29; ++motor) {
                auto& command = FSMState::lowcmd->msg_.motor_cmd()[motor];
                command.q() = filtered[motor];
                command.dq() = 0;
                command.tau() = 0;
            }
        }
        last_publish_time_ = now;
        writeControllerTrace(now);
        } catch (const std::exception& error) {
            supervisor_->latch(error.what());
            spdlog::error("Safety stop: {}", error.what());
            changeState(FSMStringMap.right.at("Passive"));
            writeDamping();
        } catch (...) {
            supervisor_->latch("Unknown control loop exception");
            changeState(FSMStringMap.right.at("Passive"));
            writeDamping();
        }
        FSMState::lowcmd->unlockAndPublish();
    }

    void changeState(int next)
    {
        for (auto& state : states) {
            if (state->isState(next)) {
                if (state->getStateString() != "Passive"
                    && (!currentState->canExitTo(state->getStateString())
                        || !state->canEnterFrom(currentState->getStateString()))) {
                    const double now=wbc_deploy::monotonicSeconds();
                    if(now-last_blocked_warning_>=.5) {
                        spdlog::warn("Manual switch blocked: stand still near nominal pose before switching {} -> {}",
                            currentState->getStateString(), state->getStateString());
                        last_blocked_warning_=now;
                    }
                    return;
                }
                currentState->exit();
                currentState = state;
                currentState->enter();
                spdlog::info("FSM: {}", currentState->getStateString());
                return;
            }
        }
    }

    void readSensor()
    {
        std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
        const auto& message = FSMState::lowstate->msg_;
        // The DDS callback updates these timestamps under this same mutex.
        // Use the times belonging to this snapshot, including when the next
        // packet arrives between readSensor() and the watchdog check.
        sensor_valid_time_ = FSMState::lowstate->lastValidTime();
        sensor_progress_time_ = FSMState::lowstate->lastProgressTime();
        sensor_tick_=message.tick();
        sensor_machine_mode_ = message.mode_machine();
        sensor_mode_pr_ = message.mode_pr();
        sensor_q_.resize(29);
        sensor_dq_.resize(29);
        sensor_temperature_.resize(58);
        for (size_t motor = 0; motor < 29; ++motor) {
            sensor_q_[motor] = message.motor_state()[motor].q();
            sensor_dq_[motor] = message.motor_state()[motor].dq();
            const auto& temperature = message.motor_state()[motor].temperature();
            sensor_temperature_[2 * motor] = temperature[0];
            sensor_temperature_[2 * motor + 1] = temperature[1];
        }
        sensor_gyro_.assign(message.imu_state().gyroscope().begin(), message.imu_state().gyroscope().end());
        sensor_quat_.assign(message.imu_state().quaternion().begin(), message.imu_state().quaternion().end());
    }

    void writeDamping()
    {
        for (size_t motor = 0; motor < 29; ++motor) {
            auto& command = FSMState::lowcmd->msg_.motor_cmd()[motor];
            command.mode() = 1;
            command.q() = sensor_q_.size() == 29 && std::isfinite(sensor_q_[motor]) ? sensor_q_[motor] : 0.0f;
            command.kp() = 0;
            command.dq() = 0;
            command.tau() = 0;
            const float speed = sensor_dq_.size() == 29 && std::isfinite(sensor_dq_[motor])
                ? std::abs(sensor_dq_[motor]) : safety_config_.max_joint_velocity;
            command.kd() = std::min(safety_config_.damping_kd,
                torque_config_.joint_max_torque[motor] * torque_config_.fraction / std::max(speed, 0.01f));
        }
    }

    void writeControllerTrace(double now) {
        if(!trace_.is_open() || now-last_trace_time_<.019)return;
        last_trace_time_=now;
        std::vector<float> executed(29);
        for(int i=0;i<29;++i)executed[i]=FSMState::lowcmd->msg_.motor_cmd()[i].q();
        auto raw=currentState->policyTargets();if(raw.size()!=29)raw=executed;
        float maximum=0.f;int hits=0;
        for(int i=0;i<29;++i){const float delta=std::abs(raw[i]-executed[i]);maximum=std::max(maximum,delta);if(delta>1.e-6f)++hits;}
        const auto state=currentState->getStateString();
        const auto mode=state=="FixStand"?"nominal_ready":
            (state=="HolosomaLoco"?"nominal_stand":
            (state=="Wbc_Tracking"?(currentState->nominalStandConfirmed()?"nominal_stand":"tracking"):"passive"));
        trace_<<std::setprecision(12)<<now<<','<<sensor_tick_<<','<<currentState->referenceFrame()<<','<<mode<<','
            <<currentState->referenceFinished()<<','<<currentState->nominalStandConfirmed()<<','<<maximum<<','<<hits<<','<<last_publish_time_;
        for(const auto* vector:{&sensor_q_,&sensor_dq_,&raw,&executed})for(float v:*vector)trace_<<','<<v;
        for(float v:sensor_quat_)trace_<<','<<v;for(float v:sensor_gyro_)trace_<<','<<v;
        trace_<<'\n';trace_.flush();
    }

    std::shared_ptr<BaseState> currentState;
    unitree::common::RecurrentThreadPtr fsm_thread_;
    std::unique_ptr<wbc_deploy::SafetySupervisor> supervisor_;
    std::unique_ptr<wbc_deploy::CommandFilter> command_filter_;
    wbc_deploy::SafetyConfig safety_config_;
    wbc_deploy::PdTorqueClipConfig torque_config_;
    std::function<bool(const unitree::common::UnitreeJoystick&)> emergency_;
    std::atomic<bool> shutdown_requested_{false};
    bool require_tick_progress_ = true;
    double last_publish_time_ = 0.0;
    std::vector<float> sensor_q_, sensor_dq_, sensor_gyro_, sensor_quat_, sensor_temperature_;
    std::ofstream trace_;
    double last_trace_time_=0.;
    std::uint32_t sensor_tick_=0;
    double sensor_valid_time_ = 0.;
    double sensor_progress_time_ = 0.;
    std::uint8_t sensor_machine_mode_ = 0;
    std::uint8_t expected_machine_mode_ = 0;
    std::uint8_t sensor_mode_pr_ = 0;
};
