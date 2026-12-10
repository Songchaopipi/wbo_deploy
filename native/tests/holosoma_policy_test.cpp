#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#if __has_include("holosoma_policy.h")
#include "holosoma_policy.h"
#include "ddc_stand_prepare.h"

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

int main() {
    try {
        using namespace wbc_deploy;
        const std::vector<float> nominal(29, .1f);
        HolosomaFeatures features(nominal);
        isaaclab::ArticulationData data;
        data.joint_pos = Eigen::VectorXf::Constant(29, .3f);
        data.joint_vel = Eigen::VectorXf::Constant(29, 2.f);
        data.root_ang_vel_b = Eigen::Vector3f(1, 2, 3);
        data.projected_gravity_b = Eigen::Vector3f(0, 0, -1);
        auto obs = features.build(data, {0, 0, 0});
        check(obs.size() == 100, "Expected 100 observations");
        check(obs[0] == 0 && obs[28] == 0, "Reset last action must be zero");
        check(obs[29] == .25f && obs[31] == .75f, "Gyro order/scale mismatch");
        check(obs[32] == 0 && obs[33] == 0 && obs[34] == 0, "Standing commands not zero");
        check(obs[35] == -1 && obs[36] == -1, "Standing phases must both be pi");
        check(std::abs(obs[37] - .2f) < 1e-6 && std::abs(obs[66] - .1f) < 1e-6,
              "Joint position/velocity scale mismatch");
        check(obs[97] == -1 && std::abs(obs[98]) < 1e-6, "Gravity/phase order mismatch");
        features.acceptAction(std::vector<float>(29, 200));
        obs = features.build(data, {.3f, -.2f, .4f});
        check(obs[0] == 100, "Last action must store clipped raw action, not scaled action");
        check(obs[32] == .4f && obs[33] == .3f && obs[34] == -.2f, "Command alphabetical order mismatch");
        check(obs[35] == 1 && obs[36] == -1, "Walking must restart phases at 0, pi");
        obs = features.build(data, {.3f, -.2f, .4f});
        check(std::abs(obs[98] - std::sin(2 * 3.141592653589793 * .02)) < 1e-6,
              "Phase must advance before inference at 50 Hz");
        features.reset();
        check(features.build(data, {0, 0, 0})[0] == 0, "Re-entry leaked previous actions");
        bool rejected = false;
        data.joint_vel[0] = std::numeric_limits<float>::quiet_NaN();
        try { features.build(data, {0, 0, 0}); } catch (const std::exception&) { rejected = true; }
        check(rejected, "Non-finite sensor accepted");
        data.joint_vel.setZero();
        data.root_ang_vel_b.setZero();
        check(holosomaTransitionReady(data, nominal, true), "Stationary nominal-compatible entry rejected");
        data.joint_vel[3] = 2;
        check(!holosomaTransitionReady(data, nominal, true), "Moving tracking handover accepted");
        data.joint_vel.setZero();
        data.projected_gravity_b = Eigen::Vector3f(1, 0, 0);
        check(!holosomaTransitionReady(data, nominal, false), "Tilted fallback entry accepted");

        HolosomaCommand command;
        check(command.update({1, 1, 1}, false, .02) == std::array<float, 3>{0, 0, 0},
              "Joystick moved robot before walk enable");
        auto cmd = command.update({1, -1, 1}, true, .02);
        check(cmd[0] > 0 && cmd[0] <= .011f, "Command acceleration is unbounded");
        for (int i = 0; i < 100; ++i) cmd = command.update({1, -1, 1}, true, .02);
        check(cmd[0] == .3f && cmd[1] == -.2f && cmd[2] == .4f, "Command caps mismatch");
        for (int i = 0; i < 100; ++i) cmd = command.update({1, -1, 1}, false, .02);
        check(cmd == std::array<float, 3>{0, 0, 0}, "Stand toggle failed to stop commands");

        HolosomaPolicy policy(HOLOSOMA_TEST_BUNDLE);
        data.joint_pos = Eigen::Map<const Eigen::VectorXf>(policy.nominal().data(), 29);
        data.projected_gravity_b = Eigen::Vector3f(0, 0, -1);
        // The suspended G1 may have a relaxed elbow 0.65 rad from nominal.
        // Preparation is allowed only while upright, steady and near-nominal
        // in the supporting joints. RL entry retains its original guard.
        data.joint_pos[18] += .65f;
        check(!holosomaTransitionReady(data, policy.nominal(), false), "Original RL entry unexpectedly relaxed");
        check(ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}), "Near-upright elbow preparation rejected");
        data.joint_pos[18] = policy.nominal()[18] + 1.1f;
        check(!ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}), "Excessive arm excursion accepted");
        data.joint_pos[18] = policy.nominal()[18];
        data.joint_pos[0] = policy.nominal()[0] + .7f;
        check(!ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}), "Non-nominal leg pose accepted");
        data.joint_pos[0] = policy.nominal()[0];
        data.root_ang_vel_b[0] = 1.f;
        check(!ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}), "Moving preparation accepted");
        data.joint_vel[24] = 1.0124f;
        check(ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}, true, nullptr, false),
              "Tracker reference preparation rejected measured joint or base speed");
        check(holosomaTransitionReady(data, policy.nominal(), true, false),
              "Tracker handoff rejected measured joint or base speed");
        data.joint_vel[24] = std::numeric_limits<float>::quiet_NaN();
        check(!ddcStandPreparationReady(data, policy.nominal(), SafetyConfig{}, true, nullptr, false),
              "Tracker reference preparation accepted invalid joint velocity");
        data.joint_vel.setZero();
        data.root_ang_vel_b.setZero();
        auto targets = policy.step(data, {0, 0, 0});
        check(targets.size() == 29, "Actual ONNX output width mismatch");
        for (float target : targets) check(std::isfinite(target), "ONNX produced non-finite target");
        std::cout << "Holosoma features, phases, command limits, handover guards and ONNX OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
#else
int main() {
    std::cerr << "Missing Holosoma observation/policy adapter\n";
    return 1;
}
#endif
