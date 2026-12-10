#pragma once

#include "isaaclab/assets/articulation/articulation.h"
#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <vector>

namespace isaaclab { class OrtRunner; }

namespace wbc_deploy {

// Reference velocity at the end of a tracked clip, heading frame (vx, vy, wz).
// Set by the tracker when its clip completes, consumed by Holosoma on takeover.
struct HandoffHint {
    std::atomic<bool> valid{false};
    std::atomic<float> vx{0.f}, vy{0.f}, wz{0.f};
};
HandoffHint& handoffHint();

class HolosomaFeatures {
public:
    explicit HolosomaFeatures(std::vector<float> nominal);
    void reset();
    std::vector<float> build(const isaaclab::ArticulationData& data,
                            const std::array<float, 3>& command);
    void acceptAction(const std::vector<float>& action);
    const std::vector<float>& action() const { return action_; }
private:
    std::vector<float> nominal_, action_;
    std::array<double, 2> phase_{};
    bool standing_ = false;
};

class HolosomaCommand {
public:
    void reset() { value_ = {}; }
    std::array<float, 3> update(const std::array<float, 3>& axes, bool walking, float dt);
private:
    std::array<float, 3> value_{};
};

bool holosomaTransitionReady(const isaaclab::ArticulationData& data,
                            const std::vector<float>& nominal, bool strict,
                            bool check_motion_rates = true, float preparation_tilt_rad = .3f);

class HolosomaPolicy {
public:
    explicit HolosomaPolicy(const std::filesystem::path& directory);
    ~HolosomaPolicy();
    void reset() { features_->reset(); }
    std::vector<float> step(const isaaclab::ArticulationData& data,
                            const std::array<float, 3>& command);
    const std::vector<float>& nominal() const { return nominal_; }
    const std::vector<float>& stiffness() const { return kp_; }
    const std::vector<float>& damping() const { return kd_; }
private:
    std::vector<float> nominal_, kp_, kd_;
    std::unique_ptr<HolosomaFeatures> features_;
    std::unique_ptr<isaaclab::OrtRunner> runner_;
};

}  // namespace wbc_deploy
