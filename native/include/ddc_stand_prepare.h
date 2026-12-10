#pragma once

#include "holosoma_policy.h"
#include "deploy_safety.h"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <string>

namespace wbc_deploy {
// This checks a supported preparation pose, not admissibility of the RL
// policy. The original Holosoma entry guard is evaluated again at handoff.
inline bool ddcStandPreparationReady(const isaaclab::ArticulationData& data,
    const std::vector<float>& nominal, const SafetyConfig& safety,
    bool prepare_from_current_pose = false, std::string* reason = nullptr,
    bool check_motion_rates = true) {
    const auto reject = [reason](const char* message, auto... values) {
        if (reason) *reason = fmt::format(fmt::runtime(message), values...);
        return false;
    };
    if (nominal.size()!=29 || data.joint_pos.size()!=29 || data.joint_vel.size()!=29
        || !data.joint_pos.allFinite() || !data.joint_vel.allFinite()
        || !data.root_ang_vel_b.allFinite() || !data.projected_gravity_b.allFinite())
        return reject("invalid joint or IMU data");
    Eigen::Index fastest_joint;
    if (check_motion_rates && data.joint_vel.cwiseAbs().maxCoeff(&fastest_joint) >= 1.f)
        return reject("joint {} velocity {:.4f} rad/s (absolute limit 1 rad/s)",
                      fastest_joint, data.joint_vel[fastest_joint]);
    const float angular_speed = data.root_ang_vel_b.norm();
    if (check_motion_rates && angular_speed >= .4f)
        return reject("base angular speed {:.4f} rad/s (limit 0.4 rad/s)", angular_speed);
    const float upright = -data.projected_gravity_b.z();
    if (upright <= std::cos(safety.preparation_tilt_rad))
        return reject("base tilt {:.4f} rad (limit {:.3f} rad)", std::acos(std::clamp(upright, -1.f, 1.f)), safety.preparation_tilt_rad);
    for (int i=0;i<29;++i) {
        if (!std::isfinite(nominal[i]) || nominal[i]<safety.joint_lower[i] || nominal[i]>safety.joint_upper[i])
            return reject("joint {} nominal {:.4f} rad outside [{:.4f}, {:.4f}]",
                          i, nominal[i], safety.joint_lower[i], safety.joint_upper[i]);
        if (data.joint_pos[i]<safety.joint_lower[i] || data.joint_pos[i]>safety.joint_upper[i])
            return reject("joint {} position {:.4f} rad outside [{:.4f}, {:.4f}]",
                          i, data.joint_pos[i], safety.joint_lower[i], safety.joint_upper[i]);
        const float max_offset = i >= 15 ? .9f : .6f;
        if (!prepare_from_current_pose &&
            std::abs(data.joint_pos[i]-nominal[i]) >= max_offset)
            return reject("joint {} offset {:.4f} rad (absolute limit {:.1f} rad)",
                          i, data.joint_pos[i] - nominal[i], max_offset);
    }
    return true;
}
}
