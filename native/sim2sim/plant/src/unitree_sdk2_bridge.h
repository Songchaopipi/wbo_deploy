#pragma once

#include <mujoco/mujoco.h>

#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/dds_wrapper/robots/go2/go2.h>
#include <unitree/dds_wrapper/robots/g1/g1.h>
#include <unitree/idl/hg/BmsState_.hpp>
#include <unitree/idl/hg/IMUState_.hpp>

#include <array>
#include <iostream>
#include <atomic>
#include <cmath>
#include <algorithm>
#include <limits>
#include <mutex>
#include <vector>

#include "param.h"
#include "physics_joystick.h"

#define MOTOR_SENSOR_NUM 3

inline std::atomic_bool g_unitree_control_command_ready{false};
inline constexpr int kUnitreeMaxActuators = 64;
inline std::array<std::atomic<double>, kUnitreeMaxActuators> g_unitree_control_buffer{};
// Actual applied PVT/PD diagnostics, sampled by the physics thread only.
inline std::array<std::atomic<double>, kUnitreeMaxActuators> g_command_target{}, g_pvt_target{}, g_raw_tau{};
inline std::atomic<unsigned long long> g_pvt_hits{0}, g_torque_clips{0};

struct UnitreeMujocoSnapshot
{
    bool valid = false;
    double time = 0.0;
    std::vector<double> sensordata;
    std::vector<double> qpos;
    std::vector<double> qvel;
    std::vector<double> qfrc_actuator;
    std::vector<double> xpos;
    std::vector<double> cvel;
    std::array<double, 2> foot_normal_force{0.0, 0.0};
};

inline std::mutex g_unitree_snapshot_mutex;
inline UnitreeMujocoSnapshot g_unitree_snapshot;
inline constexpr double kUnitreeBridgePeriodS = 5.0e-4;
inline constexpr int kUnitreeBridgePeriodUs = 500;
inline constexpr double kUnitreeBridgePvtDeltaPositionLimit = 0.02;
inline constexpr double kUnitreeBridgePvtLowPassFc = 50.0;

class UnitreeSDK2BridgeBase
{
public:
    UnitreeSDK2BridgeBase(mjModel *model, mjData *data)
    : mj_model_(model), mj_data_(data)
    {
        _check_sensor();
        if(param::config.print_scene_information == 1) {
            printSceneInformation();
        }
        if(param::config.use_joystick == 1) {
            if(param::config.joystick_type == "xbox") {
                joystick = std::make_shared<XBoxJoystick>(param::config.joystick_device, param::config.joystick_bits);
            } else if(param::config.joystick_type == "switch") {
                joystick  = std::make_shared<SwitchJoystick>(param::config.joystick_device, param::config.joystick_bits);
            } else {
                std::cerr << "Unsupported joystick type: " << param::config.joystick_type << std::endl;
                exit(EXIT_FAILURE);
            }
        }

    }

    virtual void start() {}

    void printSceneInformation()
    {
        auto printObjects = [this](const char* title, int count, int type, auto getIndex) {
            std::cout << "<<------------- " << title << " ------------->> " << std::endl;
            for (int i = 0; i < count; i++) {
                const char* name = mj_id2name(mj_model_, type, i);
                if (name) {
                    std::cout << title << "_index: " << getIndex(i) << ", " << "name: " << name;
                    if (type == mjOBJ_SENSOR) {
                        std::cout << ", dim: " << mj_model_->sensor_dim[i];
                    }
                    std::cout << std::endl;
                }
            }
            std::cout << std::endl;
        };
    
        printObjects("Link", mj_model_->nbody, mjOBJ_BODY, [](int i) { return i; });
        printObjects("Joint", mj_model_->njnt, mjOBJ_JOINT, [](int i) { return i; });
        printObjects("Actuator", mj_model_->nu, mjOBJ_ACTUATOR, [](int i) { return i; });
    
        int sensorIndex = 0;
        printObjects("Sensor", mj_model_->nsensor, mjOBJ_SENSOR, [&](int i) {
            int currentIndex = sensorIndex;
            sensorIndex += mj_model_->sensor_dim[i];
            return currentIndex;
        });
    }

protected:
    UnitreeMujocoSnapshot snapshot_;
    int num_motor_ = 0;
    int dim_motor_sensor_ = 0;

    mjData *mj_data_;
    mjModel *mj_model_;

    // Sensor data indices
    int imu_quat_adr_ = -1;
    int imu_gyro_adr_ = -1;
    int imu_acc_adr_ = -1;
    int frame_pos_adr_ = -1;
    int frame_vel_adr_ = -1;
    int base_body_id_ = -1;
    int root_qpos_adr_ = -1;
    int root_qvel_adr_ = -1;
    bool root_is_free_joint_ = false;

    int secondary_imu_quat_adr_ = -1;
    int secondary_imu_gyro_adr_ = -1;
    int secondary_imu_acc_adr_ = -1;
    int left_foot_body_id_ = -1;
    int right_foot_body_id_ = -1;
    std::vector<int> motor_qpos_adr_;
    std::vector<int> motor_qvel_adr_;
    std::vector<int> motor_joint_id_;
    std::vector<double> pvt_pos_des_old_;
    std::vector<double> pvt_tau_lpf_state_;
    std::vector<bool> pvt_lpf_initialized_;
    std::vector<bool> pvt_position_initialized_;
    bool has_packed_motor_sensors_ = false;

    static double signNonnegative(double value)
    {
        return value >= 0.0 ? 1.0 : -1.0;
    }

    void ensurePvtStateSize()
    {
        if (static_cast<int>(pvt_pos_des_old_.size()) != num_motor_)
        {
            pvt_pos_des_old_.assign(num_motor_, 0.0);
            pvt_tau_lpf_state_.assign(num_motor_, 0.0);
            pvt_lpf_initialized_.assign(num_motor_, false);
            pvt_position_initialized_.assign(num_motor_, false);
        }
        if (static_cast<int>(pvt_position_initialized_.size()) != num_motor_)
        {
            pvt_position_initialized_.assign(num_motor_, false);
        }
        if (static_cast<int>(pvt_lpf_initialized_.size()) != num_motor_)
        {
            pvt_lpf_initialized_.assign(num_motor_, false);
        }
    }

    double actuatorForceLimit(int motor_index) const
    {
        double limit = std::numeric_limits<double>::infinity();
        if (motor_index >= 0 && motor_index < mj_model_->nu &&
            mj_model_->actuator_forcelimited &&
            mj_model_->actuator_forcelimited[motor_index])
        {
            const double low = mj_model_->actuator_forcerange[2 * motor_index + 0];
            const double high = mj_model_->actuator_forcerange[2 * motor_index + 1];
            limit = std::min(std::abs(low), std::abs(high));
        }
        if (motor_index >= 0 &&
            motor_index < static_cast<int>(motor_joint_id_.size()))
        {
            const int joint_id = motor_joint_id_[motor_index];
            if (joint_id >= 0 && joint_id < mj_model_->njnt &&
                mj_model_->jnt_actfrclimited &&
                mj_model_->jnt_actfrclimited[joint_id])
            {
                const double low = mj_model_->jnt_actfrcrange[2 * joint_id + 0];
                const double high = mj_model_->jnt_actfrcrange[2 * joint_id + 1];
                limit = std::min(limit, std::min(std::abs(low), std::abs(high)));
            }
        }
        return limit;
    }

    bool bodyIsDescendantOf(int body_id, int ancestor_id) const
    {
        while (body_id > 0)
        {
            if (body_id == ancestor_id)
            {
                return true;
            }
            body_id = mj_model_->body_parentid[body_id];
        }
        return body_id == ancestor_id;
    }

    std::array<double, 2> footNormalForces() const
    {
        return snapshot_.foot_normal_force;
    }

    std::shared_ptr<unitree::common::UnitreeJoystick> joystick = nullptr;

    void _check_sensor()
    {
        num_motor_ = mj_model_->nu;
        dim_motor_sensor_ = MOTOR_SENSOR_NUM * num_motor_;
        has_packed_motor_sensors_ = false;
        const int first_pos_sensor = mj_name2id(mj_model_, mjOBJ_SENSOR, "left_hip_pitch_pos");
        const int first_vel_sensor = mj_name2id(mj_model_, mjOBJ_SENSOR, "left_hip_pitch_vel");
        const int first_tau_sensor = mj_name2id(mj_model_, mjOBJ_SENSOR, "left_hip_pitch_torque");
        if (first_pos_sensor >= 0 && first_vel_sensor >= 0 && first_tau_sensor >= 0)
        {
            has_packed_motor_sensors_ = true;
        }
        motor_qpos_adr_.assign(num_motor_, -1);
        motor_qvel_adr_.assign(num_motor_, -1);
        motor_joint_id_.assign(num_motor_, -1);
        for (int i = 0; i < num_motor_; ++i)
        {
            const int joint_id = mj_model_->actuator_trnid[2 * i];
            if (joint_id >= 0 && joint_id < mj_model_->njnt)
            {
                motor_joint_id_[i] = joint_id;
                motor_qpos_adr_[i] = mj_model_->jnt_qposadr[joint_id];
                motor_qvel_adr_[i] = mj_model_->jnt_dofadr[joint_id];
            }
        }
        pvt_pos_des_old_.assign(num_motor_, 0.0);
        pvt_tau_lpf_state_.assign(num_motor_, 0.0);
        pvt_lpf_initialized_.assign(num_motor_, false);
        pvt_position_initialized_.assign(num_motor_, false);
    
        // Find sensor addresses by name
        int sensor_id = -1;
        
        // IMU quaternion
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu_quat");
        if (sensor_id < 0) {
            sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu-pelvis-orientation");
        }
        if (sensor_id >= 0) {
            imu_quat_adr_ = mj_model_->sensor_adr[sensor_id];
        }
        
        // IMU gyroscope
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu_gyro");
        if (sensor_id < 0) {
            sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu-pelvis-angular-velocity");
        }
        if (sensor_id >= 0) {
            imu_gyro_adr_ = mj_model_->sensor_adr[sensor_id];
        }
        
        // IMU accelerometer
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu_acc");
        if (sensor_id < 0) {
            sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu-pelvis-linear-acceleration");
        }
        if (sensor_id >= 0) {
            imu_acc_adr_ = mj_model_->sensor_adr[sensor_id];
        }
        
        // Frame position
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "frame_pos");
        if (sensor_id >= 0) {
            frame_pos_adr_ = mj_model_->sensor_adr[sensor_id];
        }
        
        // Frame velocity
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "frame_vel");
        if (sensor_id >= 0) {
            frame_vel_adr_ = mj_model_->sensor_adr[sensor_id];
        }

        base_body_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "pelvis");
        if (base_body_id_ < 0) {
            base_body_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "base_link");
        }
        root_qpos_adr_ = -1;
        root_qvel_adr_ = -1;
        root_is_free_joint_ = false;
        for (int joint_id = 0; joint_id < mj_model_->njnt; ++joint_id) {
            if (mj_model_->jnt_type[joint_id] == mjJNT_FREE) {
                root_qpos_adr_ = mj_model_->jnt_qposadr[joint_id];
                root_qvel_adr_ = mj_model_->jnt_dofadr[joint_id];
                root_is_free_joint_ = true;
                break;
            }
            if (root_qpos_adr_ < 0 && mj_model_->jnt_type[joint_id] == mjJNT_SLIDE) {
                root_qpos_adr_ = mj_model_->jnt_qposadr[joint_id];
                root_qvel_adr_ = mj_model_->jnt_dofadr[joint_id];
            }
        }
        left_foot_body_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "left_ankle_roll_link");
        right_foot_body_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "right_ankle_roll_link");

        // Secondary IMU quaternion
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "secondary_imu_quat");
        if (sensor_id >= 0) {
            secondary_imu_quat_adr_ = mj_model_->sensor_adr[sensor_id];
        }

        // Secondary IMU gyroscope
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "secondary_imu_gyro");
        if (sensor_id >= 0) {
            secondary_imu_gyro_adr_ = mj_model_->sensor_adr[sensor_id];
        }

        // Secondary IMU accelerometer
        sensor_id = mj_name2id(mj_model_, mjOBJ_SENSOR, "secondary_imu_acc");
        if (sensor_id >= 0) {
            secondary_imu_acc_adr_ = mj_model_->sensor_adr[sensor_id];
        }
    }
};

template <typename LowCmd_t, typename LowState_t>
class RobotBridge : public UnitreeSDK2BridgeBase
{
using HighState_t = unitree::robot::go2::publisher::SportModeState;
using WirelessController_t = unitree::robot::go2::publisher::WirelessController;

public:
    RobotBridge(mjModel *model, mjData *data) : UnitreeSDK2BridgeBase(model, data)
    {
        lowcmd = std::make_shared<LowCmd_t>("rt/lowcmd");
        lowstate = std::make_unique<LowState_t>();
        lowstate->joystick = joystick;
        highstate = std::make_unique<HighState_t>();
        wireless_controller = std::make_unique<WirelessController_t>();
        wireless_controller->joystick = joystick;
    }

    void start()
    {
        thread_ = std::make_shared<unitree::common::RecurrentThread>(
            "unitree_bridge", UT_CPU_ID_NONE, kUnitreeBridgePeriodUs, [this]() { this->run(); });
    }

    virtual void run()
    {
        if(!mj_data_) return;
        {
            std::lock_guard<std::mutex> snapshot_lock(g_unitree_snapshot_mutex);
            snapshot_ = g_unitree_snapshot;
        }
        if (!snapshot_.valid) return;
        if(lowstate->joystick) { lowstate->joystick->update(); }
        // lowcmd
        {
            std::lock_guard<std::mutex> lock(lowcmd->mutex_);
            bool command_ready = false;
            ensurePvtStateSize();
            for(int i(0); i<num_motor_; i++) {
                auto & m = lowcmd->msg_.motor_cmd()[i];
                const int qpos_adr = i < static_cast<int>(motor_qpos_adr_.size()) ? motor_qpos_adr_[i] : -1;
                const int qvel_adr = i < static_cast<int>(motor_qvel_adr_.size()) ? motor_qvel_adr_[i] : -1;
                const double q_cur = has_packed_motor_sensors_ ?
                    snapshot_.sensordata[i] :
                    (qpos_adr >= 0 ? snapshot_.qpos[qpos_adr] : 0.0);
                const double dq_cur = has_packed_motor_sensors_ ?
                    snapshot_.sensordata[i + num_motor_] :
                    (qvel_adr >= 0 ? snapshot_.qvel[qvel_adr] : 0.0);
                const bool finite_position_command =
                    std::isfinite(static_cast<double>(m.q())) &&
                    std::abs(static_cast<double>(m.q())) < 1000.0;
                const bool active_command =
                    std::abs(static_cast<double>(m.kp())) > 1.0e-6 ||
                    std::abs(static_cast<double>(m.kd())) > 1.0e-6 ||
                    std::abs(static_cast<double>(m.tau())) > 1.0e-6;
                if (finite_position_command && std::isfinite(double(m.kp())) && double(m.kp()) > 1.0e-6)
                {
                    command_ready = true;
                }
                double q_des = q_cur;
                double tau_pd = 0.0;
                if (finite_position_command)
                {
                    if (!pvt_position_initialized_[i])
                    {
                        pvt_pos_des_old_[i] = q_cur;
                        pvt_position_initialized_[i] = true;
                    }
                    double delta = static_cast<double>(m.q()) - pvt_pos_des_old_[i];
                    if (std::abs(delta) >= kUnitreeBridgePvtDeltaPositionLimit)
                    {
                        delta = kUnitreeBridgePvtDeltaPositionLimit * signNonnegative(delta);
                        g_pvt_hits.fetch_add(1, std::memory_order_relaxed);
                    }
                    q_des = pvt_pos_des_old_[i] + delta;
                    tau_pd = static_cast<double>(m.kp()) * (q_des - q_cur) +
                             static_cast<double>(m.kd()) * (static_cast<double>(m.dq()) - dq_cur);
                }

                const double alpha =
                    kUnitreeBridgePeriodS /
                    (kUnitreeBridgePeriodS +
                     1.0 / (2.0 * 3.1415 * kUnitreeBridgePvtLowPassFc));
                double tau_pd_filtered = tau_pd;
                if (pvt_lpf_initialized_[i])
                {
                    tau_pd_filtered =
                        (1.0 - alpha) * pvt_tau_lpf_state_[i] + alpha * tau_pd;
                }
                pvt_tau_lpf_state_[i] = tau_pd_filtered;
                pvt_lpf_initialized_[i] = true;

                double tau_cmd = tau_pd_filtered + static_cast<double>(m.tau());
                const double limit = actuatorForceLimit(i);
                if (std::isfinite(limit) && limit > 0.0 && std::abs(tau_cmd) >= limit)
                {
                    g_torque_clips.fetch_add(1, std::memory_order_relaxed);
                    tau_cmd = signNonnegative(tau_cmd) * limit;
                }
                if (i < kUnitreeMaxActuators)
                {
                    g_command_target[i].store(double(m.q()), std::memory_order_relaxed);
                    g_pvt_target[i].store(q_des, std::memory_order_relaxed);
                    g_raw_tau[i].store(tau_pd + double(m.tau()), std::memory_order_relaxed);
                    g_unitree_control_buffer[i].store(tau_cmd, std::memory_order_relaxed);
                }
                pvt_pos_des_old_[i] = q_des;
            }
            if (command_ready)
            {
                g_unitree_control_command_ready.store(true);
            }
        }

        // lowstate
        if(lowstate->trylock()) {
            for(int i(0); i<num_motor_; i++) {
                if (has_packed_motor_sensors_) {
                    lowstate->msg_.motor_state()[i].q() = snapshot_.sensordata[i];
                    lowstate->msg_.motor_state()[i].dq() = snapshot_.sensordata[i + num_motor_];
                    lowstate->msg_.motor_state()[i].tau_est() = snapshot_.sensordata[i + 2 * num_motor_];
                } else {
                    const int qpos_adr = i < static_cast<int>(motor_qpos_adr_.size()) ? motor_qpos_adr_[i] : -1;
                    const int qvel_adr = i < static_cast<int>(motor_qvel_adr_.size()) ? motor_qvel_adr_[i] : -1;
                    lowstate->msg_.motor_state()[i].q() =
                        qpos_adr >= 0 ? snapshot_.qpos[qpos_adr] : 0.0;
                    lowstate->msg_.motor_state()[i].dq() =
                        qvel_adr >= 0 ? snapshot_.qvel[qvel_adr] : 0.0;
                    lowstate->msg_.motor_state()[i].tau_est() =
                        qvel_adr >= 0 ? snapshot_.qfrc_actuator[qvel_adr] : 0.0;
                }
            }
            
            if(imu_quat_adr_ >= 0) {
                lowstate->msg_.imu_state().quaternion()[0] = snapshot_.sensordata[imu_quat_adr_ + 0];
                lowstate->msg_.imu_state().quaternion()[1] = snapshot_.sensordata[imu_quat_adr_ + 1];
                lowstate->msg_.imu_state().quaternion()[2] = snapshot_.sensordata[imu_quat_adr_ + 2];
                lowstate->msg_.imu_state().quaternion()[3] = snapshot_.sensordata[imu_quat_adr_ + 3];
            } else if (root_is_free_joint_ &&
                       root_qpos_adr_ >= 0 &&
                       root_qpos_adr_ + 6 < mj_model_->nq) {
                // Fall back to the free-joint quaternion when no IMU sensor is present.
                lowstate->msg_.imu_state().quaternion()[0] = snapshot_.qpos[root_qpos_adr_ + 3];
                lowstate->msg_.imu_state().quaternion()[1] = snapshot_.qpos[root_qpos_adr_ + 4];
                lowstate->msg_.imu_state().quaternion()[2] = snapshot_.qpos[root_qpos_adr_ + 5];
                lowstate->msg_.imu_state().quaternion()[3] = snapshot_.qpos[root_qpos_adr_ + 6];
            }

            if (imu_quat_adr_ >= 0 ||
                (root_is_free_joint_ &&
                 root_qpos_adr_ >= 0 &&
                 root_qpos_adr_ + 6 < mj_model_->nq)) {
                double w = lowstate->msg_.imu_state().quaternion()[0];
                double x = lowstate->msg_.imu_state().quaternion()[1];
                double y = lowstate->msg_.imu_state().quaternion()[2];
                double z = lowstate->msg_.imu_state().quaternion()[3];

                lowstate->msg_.imu_state().rpy()[0] = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
                lowstate->msg_.imu_state().rpy()[1] = asin(2 * (w * y - z * x));
                lowstate->msg_.imu_state().rpy()[2] = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
            }
            
            if(imu_gyro_adr_ >= 0) {
                lowstate->msg_.imu_state().gyroscope()[0] = snapshot_.sensordata[imu_gyro_adr_ + 0];
                lowstate->msg_.imu_state().gyroscope()[1] = snapshot_.sensordata[imu_gyro_adr_ + 1];
                lowstate->msg_.imu_state().gyroscope()[2] = snapshot_.sensordata[imu_gyro_adr_ + 2];
            } else if (root_is_free_joint_ &&
                       root_qvel_adr_ >= 0 &&
                       root_qvel_adr_ + 5 < mj_model_->nv) {
                // Free-joint rotational velocity is expressed in the local body frame.
                lowstate->msg_.imu_state().gyroscope()[0] = snapshot_.qvel[root_qvel_adr_ + 3];
                lowstate->msg_.imu_state().gyroscope()[1] = snapshot_.qvel[root_qvel_adr_ + 4];
                lowstate->msg_.imu_state().gyroscope()[2] = snapshot_.qvel[root_qvel_adr_ + 5];
            }

            if(imu_acc_adr_ >= 0) {
                lowstate->msg_.imu_state().accelerometer()[0] = snapshot_.sensordata[imu_acc_adr_ + 0];
                lowstate->msg_.imu_state().accelerometer()[1] = snapshot_.sensordata[imu_acc_adr_ + 1];
                lowstate->msg_.imu_state().accelerometer()[2] = snapshot_.sensordata[imu_acc_adr_ + 2];
            }
            
            lowstate->msg_.tick() = std::round(snapshot_.time / kUnitreeBridgePeriodS);
            lowstate->unlockAndPublish();
        }
        // highstate
        if(highstate->trylock()) {
            if(frame_pos_adr_ >= 0) {
                highstate->msg_.position()[0] = snapshot_.sensordata[frame_pos_adr_ + 0];
                highstate->msg_.position()[1] = snapshot_.sensordata[frame_pos_adr_ + 1];
                highstate->msg_.position()[2] = snapshot_.sensordata[frame_pos_adr_ + 2];
            } else if (mj_model_->nq >= 3) {
                // Fall back to floating-base position when no frame sensor is present.
                const int adr = root_qpos_adr_ >= 0 ? root_qpos_adr_ : 0;
                highstate->msg_.position()[0] = adr + 0 < mj_model_->nq ? snapshot_.qpos[adr + 0] : 0.0;
                highstate->msg_.position()[1] = adr + 1 < mj_model_->nq ? snapshot_.qpos[adr + 1] : 0.0;
                highstate->msg_.position()[2] = adr + 2 < mj_model_->nq ? snapshot_.qpos[adr + 2] : 0.0;
            } else if (base_body_id_ >= 0) {
                highstate->msg_.position()[0] = snapshot_.xpos[3 * base_body_id_ + 0];
                highstate->msg_.position()[1] = snapshot_.xpos[3 * base_body_id_ + 1];
                highstate->msg_.position()[2] = snapshot_.xpos[3 * base_body_id_ + 2];
            }
            if(frame_vel_adr_ >= 0) {
                highstate->msg_.velocity()[0] = snapshot_.sensordata[frame_vel_adr_ + 0];
                highstate->msg_.velocity()[1] = snapshot_.sensordata[frame_vel_adr_ + 1];
                highstate->msg_.velocity()[2] = snapshot_.sensordata[frame_vel_adr_ + 2];
            } else if (mj_model_->nv >= 3) {
                // Use generalized translational velocity, not spatial body velocity.
                const int adr = root_qvel_adr_ >= 0 ? root_qvel_adr_ : 0;
                highstate->msg_.velocity()[0] = adr + 0 < mj_model_->nv ? snapshot_.qvel[adr + 0] : 0.0;
                highstate->msg_.velocity()[1] = adr + 1 < mj_model_->nv ? snapshot_.qvel[adr + 1] : 0.0;
                highstate->msg_.velocity()[2] = adr + 2 < mj_model_->nv ? snapshot_.qvel[adr + 2] : 0.0;
            } else if (base_body_id_ >= 0) {
                highstate->msg_.velocity()[0] = snapshot_.cvel[6 * base_body_id_ + 3];
                highstate->msg_.velocity()[1] = snapshot_.cvel[6 * base_body_id_ + 4];
                highstate->msg_.velocity()[2] = snapshot_.cvel[6 * base_body_id_ + 5];
            }
            const auto foot_force = footNormalForces();
            highstate->msg_.foot_force()[0] =
                static_cast<int16_t>(std::clamp(foot_force[0], 0.0, 32767.0));
            highstate->msg_.foot_force()[1] =
                static_cast<int16_t>(std::clamp(foot_force[1], 0.0, 32767.0));
            highstate->unlockAndPublish();
        }
        // wireless_controller
        if(wireless_controller->joystick) {
            wireless_controller->unlockAndPublish();
        }
    }

    std::unique_ptr<HighState_t> highstate;
    std::unique_ptr<WirelessController_t> wireless_controller;
    std::shared_ptr<LowCmd_t> lowcmd;
    std::unique_ptr<LowState_t> lowstate;
    
private:
    unitree::common::RecurrentThreadPtr thread_;
};

using Go2Bridge = RobotBridge<unitree::robot::go2::subscription::LowCmd, unitree::robot::go2::publisher::LowState>;

class G1Bridge : public RobotBridge<unitree::robot::g1::subscription::LowCmd, unitree::robot::g1::publisher::LowState>
{
public:
    G1Bridge(mjModel *model, mjData *data) : RobotBridge(model, data)
    {
        if (param::config.robot.find("g1") != std::string::npos) {
            auto* g1_lowstate = dynamic_cast<unitree::robot::g1::publisher::LowState*>(lowstate.get());
            if (g1_lowstate) {
                auto scene = param::config.robot_scene.filename().string();
                g1_lowstate->msg_.mode_machine() = mj_model_->nu == 23 ? 4 : 5;
            }
        }

        bmsstate = std::make_unique<BmsState_t>("rt/lf/bmsstate");
        bmsstate->msg_.soc() = 100;

        secondary_imustate = std::make_unique<IMUState_t>("rt/secondary_imu");
    }

    void run() override
    {
        RobotBridge::run();
        if (!snapshot_.valid) return;

        // secondary IMU state
        if (secondary_imustate->trylock()) {
            if(secondary_imu_quat_adr_ >= 0) {
                secondary_imustate->msg_.quaternion()[0] = snapshot_.sensordata[secondary_imu_quat_adr_ + 0];
                secondary_imustate->msg_.quaternion()[1] = snapshot_.sensordata[secondary_imu_quat_adr_ + 1];
                secondary_imustate->msg_.quaternion()[2] = snapshot_.sensordata[secondary_imu_quat_adr_ + 2];
                secondary_imustate->msg_.quaternion()[3] = snapshot_.sensordata[secondary_imu_quat_adr_ + 3];

                double w = secondary_imustate->msg_.quaternion()[0];
                double x = secondary_imustate->msg_.quaternion()[1];
                double y = secondary_imustate->msg_.quaternion()[2];
                double z = secondary_imustate->msg_.quaternion()[3];

                secondary_imustate->msg_.rpy()[0] = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
                secondary_imustate->msg_.rpy()[1] = asin(2 * (w * y - z * x));
                secondary_imustate->msg_.rpy()[2] = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
            }

            if(secondary_imu_gyro_adr_ >= 0) {
                secondary_imustate->msg_.gyroscope()[0] = snapshot_.sensordata[secondary_imu_gyro_adr_ + 0];
                secondary_imustate->msg_.gyroscope()[1] = snapshot_.sensordata[secondary_imu_gyro_adr_ + 1];
                secondary_imustate->msg_.gyroscope()[2] = snapshot_.sensordata[secondary_imu_gyro_adr_ + 2];
            }

            if(secondary_imu_acc_adr_ >= 0) {
                secondary_imustate->msg_.accelerometer()[0] = snapshot_.sensordata[secondary_imu_acc_adr_ + 0];
                secondary_imustate->msg_.accelerometer()[1] = snapshot_.sensordata[secondary_imu_acc_adr_ + 1];
                secondary_imustate->msg_.accelerometer()[2] = snapshot_.sensordata[secondary_imu_acc_adr_ + 2];
            }

            secondary_imustate->unlockAndPublish();
        }

        // In practice, bmsstate is sent at a low frequency; here it is sent with the main loop
        bmsstate->unlockAndPublish();
    }

    using BmsState_t = unitree::robot::RealTimePublisher<unitree_hg::msg::dds_::BmsState_>;
    using IMUState_t = unitree::robot::RealTimePublisher<unitree_hg::msg::dds_::IMUState_>;
    std::unique_ptr<BmsState_t> bmsstate;
    std::unique_ptr<IMUState_t> secondary_imustate;
};
