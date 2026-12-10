#include "deploy_preflight.h"
#include "State_WbcTracking.h"
#include "wbc_tracking_params.h"
#include "wbc_mdp_registrations.h"
#include "wbo_observation_runtime.h"
#include "deploy_safety.h"
#include "param.h"
#include "motion_npz.h"
#include "bundle_integrity.h"
#include "supermimic_policy.h"
#include "holosoma_policy.h"

#include <cmath>
#include <iostream>
#include <set>
#include "standing_playlist.h"

namespace wbc_deploy {

void runDeployPreflight(bool require_manifest)
{
    ensure_mdp_registered();
    const auto root = param::config;
    const auto state = root["FSM"]["Wbc_Tracking"];
    const bool held_required = root["safety"]["require_held_deadman"].as<bool>(true);
    const bool held_configured = !state["deadman"].as<std::string>("").empty();
    if (require_manifest && held_required && !held_configured) {
        throw std::runtime_error("Real-robot WBC requires a held deadman unless explicitly configured for latched enable");
    }
    const auto end_state = state["end_state"].as<std::string>("FixStand");
    if (end_state != "FixStand" && end_state != "Passive" && end_state != "Hold"
        && end_state != "HolosomaLoco") {
        throw std::runtime_error("Invalid WBC end_state");
    }
    if (end_state == "HolosomaLoco" && !root["FSM"]["_"]["HolosomaLoco"]) {
        throw std::runtime_error("Holosoma end_state requires an enabled HolosomaLoco FSM");
    }
    if (state["transitions"] && state["transitions"]["FixStand"]) {
        throw std::runtime_error("Direct WBC-to-FixStand transitions bypass terminal guards; use clip_stop and end_state");
    }
    const auto policy_dir = param::resolve_policy_dir(param::config_string(state, "policy_dir",
        param::config_string(root, "policy_dir", "config/policy/wbc")));
    std::unique_ptr<SuperMimicPolicy> supermimic;
    YAML::Node deploy;
    const auto backend = state["policy_backend"].as<std::string>("wbt");
    if (backend == "supermimic" || backend == "instanttrack" || backend == "ddc" || backend == "supermimic_tracking") {
        supermimic = std::make_unique<SuperMimicPolicy>(policy_dir, backend);
        if (backend == "supermimic_tracking" && require_manifest) {
            const auto report = YAML::LoadFile((policy_dir / "params/export_report.json").string());
            const auto parity = report["cpp_parity"];
            const auto manifest = YAML::LoadFile((policy_dir / "bundle_manifest.json").string());
            if (manifest["controller_sha256"].as<std::string>() != sha256File("/proc/self/exe")) {
                throw std::runtime_error("Full-corpus tracking parity was tested with a different controller binary");
            }
            if (!parity || parity["frames"].as<int>(0) < 200
                || parity["max_observation_error"].as<double>(1.) >= 1e-4
                || parity["max_goal_error"].as<double>(1.) >= 1e-4
                || parity["max_action_error"].as<double>(1.) >= 1e-4
                || parity["max_target_error"].as<double>(1.) >= 1e-4) {
                throw std::runtime_error("Full-corpus tracking requires a passing offline C++ parity report");
            }
        }
        if(backend=="ddc" && require_manifest && !supermimic->nominalLifecycle())
            throw std::runtime_error("Hardware DDC requires nominal lifecycle version 2; legacy appended recovery weights are evaluation-only");
        if(backend=="ddc" && state["nominal_lifecycle"].as<bool>(false) && !supermimic->nominalLifecycle())
            throw std::runtime_error("Nominal lifecycle version 2 is required by this controller profile; legacy weights are evaluation-only");
        if(backend=="ddc" && supermimic->nominalLifecycle()) {
            const auto ready=root["FSM"]["FixStand"];
            if(root["FSM"]["_"]["FixStand"]["type"].as<std::string>("")!="DdcNominalReady")
                throw std::runtime_error("DDC lifecycle requires Holosoma-backed DdcNominalReady before tracking");
            const auto ready_policy=param::resolve_policy_dir(ready["policy_dir"].as<std::string>());
            if(ready_policy!=policy_dir)
                throw std::runtime_error("NominalReady and tracking must use the same verified actor bundle");
            if (!root["FSM"]["_"]["HolosomaLoco"] || !ready["standing_policy_dir"]
                || param::resolve_path_under_proj(ready["standing_policy_dir"].as<std::string>())
                   != param::resolve_path_under_proj(root["FSM"]["HolosomaLoco"]["policy_dir"].as<std::string>()))
                throw std::runtime_error("DDC nominal preparation and terminal standing must share the Holosoma policy");
        }
        deploy = supermimic->deploymentConfig();
    } else {
        if (backend != "wbt") throw std::runtime_error("Unknown policy backend: " + backend);
        deploy = load_policy_config(policy_dir);
        validateBundleIntegrity(policy_dir, deploy, require_manifest);
    }
    const auto safety = loadSafetyConfig(root["safety"]);
    if (root["FSM"]["_"]["HolosomaLoco"]) {
        HolosomaPolicy fallback(param::resolve_path_under_proj(
            root["FSM"]["HolosomaLoco"]["policy_dir"].as<std::string>()));
        isaaclab::ArticulationData stationary;
        stationary.joint_pos = Eigen::Map<const Eigen::VectorXf>(fallback.nominal().data(), 29);
        stationary.joint_vel = Eigen::VectorXf::Zero(29);
        stationary.root_ang_vel_b = Eigen::Vector3f::Zero();
        stationary.projected_gravity_b = Eigen::Vector3f(0, 0, -1);
        fallback.step(stationary, {0, 0, 0});
        const auto nominal = root["FSM"]["FixStand"]["qs"];
        const auto prepared_pose = nominal[nominal.size() - 1].as<std::vector<float>>();
        if (prepared_pose.size() != 29) throw std::runtime_error("Fallback requires 29-DOF nominal stand");
        for (size_t i = 0; i < 29; ++i) {
            if (!std::isfinite(prepared_pose[i]) || std::abs(prepared_pose[i] - fallback.nominal()[i]) > .45f)
                throw std::runtime_error("Holosoma/FixStand nominal poses are too far apart");
        }
        if (safety.policy_timeout_s < .02) throw std::runtime_error("Holosoma needs a 50 Hz policy watchdog");
        std::cout << "Holosoma preflight OK: obs=100, actions=29, dt=0.02, default=stand, "
                     "limits(vx,vy,wz)=(0.3,0.2,0.4), manual switch only (offline, no DDS initialized)\n";
    }
    const auto initial_state = root["simulation_initial_state"].as<std::string>("Wbc_Tracking");
    if (initial_state != "Wbc_Tracking" && (initial_state != "HolosomaLoco" || !root["FSM"]["_"]["HolosomaLoco"]))
        throw std::runtime_error("Invalid simulation initial policy state");
    validate_safety_torque_config(load_pd_torque_clip_config(state, 29), 29);
    auto validate_vector = [](const YAML::Node& values, const std::string& name) {
        const auto parsed = values.as<std::vector<float>>();
        if (parsed.size() != 29 || !std::all_of(parsed.begin(), parsed.end(),
            [](float value) { return std::isfinite(value); })) {
            throw std::runtime_error(name + " must contain 29 finite entries");
        }
        return parsed;
    };
    validate_vector(root["FSM"]["Passive"]["kd"], "Passive.kd");
    for (const auto* state_name : {"FixStand", "FloorReady"}) {
        if (!root["FSM"]["_"][state_name]) continue;
        const auto block = root["FSM"][state_name];
        for (const auto* gain : {"kp", "kd"}) {
            const auto values = validate_vector(block[gain], std::string(state_name) + "." + gain);
            if (std::any_of(values.begin(), values.end(), [](float value) { return value < 0; })) {
                throw std::runtime_error("Negative FSM gains");
            }
        }
        const auto times = block["ts"].as<std::vector<float>>();
        if (times.size() < 2 || times.front() != 0 || times.back() <= 0
            || !std::all_of(times.begin(), times.end(), [](float value) { return std::isfinite(value); })
            || std::adjacent_find(times.begin(), times.end(), std::greater_equal<float>()) != times.end()) {
            throw std::runtime_error("FSM interpolation times must start at zero and strictly increase");
        }
        if (std::string(state_name) == "FixStand") {
            if (block["qs"].size() != times.size()) throw std::runtime_error("FixStand qs/ts length mismatch");
            for (size_t index = 0; index < block["qs"].size(); ++index) {
                const auto pose = block["qs"][index];
                if (index == 0 && pose.IsSequence() && pose.size() == 0) continue;
                validate_vector(pose, "FixStand.qs");
            }
        } else if (times.size() != 2) {
            throw std::runtime_error("FloorReady requires two interpolation times");
        }
    }
    for (const auto* key : {"stiffness", "damping", "default_joint_pos"}) {
        validate_vector(deploy[key], key);
    }
    const auto mapping = deploy["joint_ids_map"].as<std::vector<int>>();
    if (mapping.size() != 29) throw std::runtime_error("G1 requires 29 joint IDs");
    for (size_t joint = 0; joint < mapping.size(); ++joint) {
        if (mapping[joint] != static_cast<int>(joint)) {
            throw std::runtime_error("This G1 deployment requires canonical SDK joint order");
        }
    }
    const float step_dt = deploy["step_dt"].as<float>();
    if (!std::isfinite(step_dt) || step_dt <= 0 || step_dt > safety.policy_timeout_s) {
        throw std::runtime_error("Invalid policy timestep or policy watchdog is shorter than one timestep");
    }
    const auto tracking = deploy["wbc_tracking"];
    if (!supermimic) configureWboObservationRuntime(tracking, policy_dir / "params");
    const auto clips_dir = param::resolve_path_under_proj(param::config_string(state, "clips_dir",
        param::config_string(root, "clips_dir", "config/clips")));
    auto manifest = std::filesystem::path(param::config_string(state, "clips_manifest",
        param::config_string(root, "clips_manifest", "manifest.yaml")));
    if (manifest.is_relative()) manifest = clips_dir / manifest;
    validateMotionLibraryIntegrity(clips_dir, manifest, require_manifest);
    const auto clips = YAML::LoadFile(manifest.string());
    const auto anchor = tracking["anchor_body_name"].as<std::string>("torso_link");
    const auto configured = state["standing_playlist"];
    const bool automatic = state["auto_play_on_entry"].as<bool>(false);
    if (automatic && (state["pose_clips"].size() || (!configured && clips["clips"].size() != 1)))
        throw std::runtime_error("Automatic playback requires a single clip or a standing playlist, without pose clips");
    StandingPlaylist playlist;
    std::string initial;
    bool found_default = false;
    if (configured) {
        if (!configured.IsSequence() || configured.size() == 0 || configured.size() != clips["clips"].size()
            || backend != "supermimic_tracking" || !automatic || end_state != "HolosomaLoco"
            || !root["FSM"]["_"]["TrackingPrepare"] || !root["FSM"]["_"]["HolosomaLoco"]
            || state["time_start"].as<float>(0.f) != 0.f)
            throw std::runtime_error("Invalid standing playlist or guarded tracking profile");
        initial = clips["default"].as<std::string>("");
    }
    std::set<std::string> names;
    std::shared_ptr<WbcMotionLoader> first;
    for (const auto& entry : clips["clips"]) {
        if (supermimic) supermimic->validateMotionFile(clips_dir / entry["file"].as<std::string>());
        const auto name = entry["name"].as<std::string>();
        if (!names.insert(name).second) throw std::runtime_error("Duplicate clip name: " + name);
        auto motion = std::make_shared<WbcMotionLoader>(
            (clips_dir / entry["file"].as<std::string>()).string(), anchor, step_dt);
        if(supermimic && supermimic->nominalLifecycle()) {
            const auto nominal=supermimic->nominalPosition();
            const auto stand=root["FSM"]["FixStand"]["qs"];
            const auto target=stand[stand.size()-1].as<std::vector<float>>();
            const auto goal=motion->policyGoal();
            if(target.size()!=29 || goal.size()!=363 || goal.back()!=1.f)
                throw std::runtime_error("Nominal lifecycle requires a trained initial standing frame");
            const auto initial=motion->joint_pos();const auto rate=motion->joint_vel();
            for(size_t i=0;i<29;++i) {
                if(std::abs(target[i]-nominal[i])>2.e-6f || std::abs(initial[i]-nominal[i])>2.e-6f || std::abs(rate[i])>2.e-6f)
                    throw std::runtime_error("Nominal lifecycle/FixStand initial pose must match all29 nominal angles and zero rates");
            }
        }
        // The explicit loopback mode tests recovery by zeroing endpoint velocities.
        if (end_state == "Hold" && (!param::simulation_reference_start || backend == "ddc")) {
            const auto dq = motion->terminal_joint_vel();
            const auto lv = motion->terminal_anchor_lin_vel_w();
            const auto av = motion->terminal_anchor_ang_vel_w();
            if (!referenceIsStationary(std::vector<float>(dq.data(), dq.data() + dq.size()),
                {lv.x(), lv.y(), lv.z()}, {av.x(), av.y(), av.z()}, safety)) {
                throw std::runtime_error("Final-reference Hold requires a stationary endpoint: " + name);
            }
        }
        if (motion->joint_pos().size() != 29) throw std::runtime_error("Clip must have 29 joints: " + name);
        if (require_manifest) {
            const auto verified = load_motion_npz((clips_dir / entry["file"].as<std::string>()).string());
            if (!verified.joint_order_verified || !verified.has_body_names || verified.fps <= 0) {
                throw std::runtime_error("Real-robot clips need explicit non-pickled joint/body names and FPS: " + name);
            }
        }
        if (configured) {
            const size_t index = playlist.entries.size();
            const auto item = configured[index];
            if (item["name"].as<std::string>() != name)
                throw std::runtime_error("Standing playlist order differs from the manifest at " + name);
            const auto pose = item["reference_pose"].as<std::vector<float>>();
            const auto q = motion->joint_pos();
            if (pose.size() != 29 || !Eigen::Map<const Eigen::VectorXf>(pose.data(), 29).allFinite()
                || (q - Eigen::Map<const Eigen::VectorXf>(pose.data(), 29)).cwiseAbs().maxCoeff() > 1.e-5f)
                throw std::runtime_error("Standing playlist reference_pose differs from frame zero: " + name);
            if (initial == name || initial == std::to_string(index) || (initial.empty() && index == 0)) {
                playlist.selected = index;
                found_default = true;
            }
            const auto preparation = item["preparation"];
            if (preparation) {
                const auto path = clips_dir / preparation["file"].as<std::string>();
                if (sha256File(path) != preparation["sha256"].as<std::string>()
                    || sha256File(clips_dir / entry["file"].as<std::string>()) != preparation["reference_sha256"].as<std::string>())
                    throw std::runtime_error("Tracking preparation or source reference checksum changed: " + name);
                const auto arrays = load_motion_npz(path.string());
                if (!arrays.joint_order_verified || !arrays.has_body_names || arrays.fps != 50.f)
                    throw std::runtime_error("Tracking preparation requires verified canonical joints, body names and 50 Hz: " + name);
                const auto sequence = std::make_shared<WbcMotionLoader>(path.string(), "pelvis", step_dt);
                auto previous = sequence->sampleFrame(0).joint_position;
                for (int i = 0; i < sequence->num_frames; ++i) {
                    const auto s = sequence->sampleFrame(i);
                    for (int j = 0; j < 29; ++j) {
                        if (s.joint_position[j] < safety.joint_lower[j] || s.joint_position[j] > safety.joint_upper[j]
                            || std::abs(s.joint_velocity[j]) > safety.max_target_velocity
                            || std::abs(s.joint_position[j] - previous[j]) > safety.max_target_velocity * step_dt + 1.e-5f)
                            throw std::runtime_error("Tracking preparation exceeds a joint bound: " + name);
                    }
                    previous = s.joint_position;
                }
                motion->setTrackingPreparation(sequence, (clips_dir / entry["file"].as<std::string>()).string());
            }
            playlist.entries.push_back({name, pose, motion});
        }
        if (!first) first = motion;
    }
    if (state["pose_clips"]) {
        const auto integrity = clips_dir / "motion_manifest.json";
        const auto checksums = std::filesystem::exists(integrity) ? YAML::LoadFile(integrity.string()) : YAML::Node{};
        for (const auto& entry : state["pose_clips"]) {
            const auto path = resolve_clip_path(clips_dir, entry.second.as<std::string>());
            if (require_manifest && !checksums["files"][path.filename().string()]) {
                throw std::runtime_error("Pose clip is not in the verified motion library: " + path.string());
            }
            WbcMotionLoader pose(path.string(), anchor, step_dt);
        }
    }
    if (!first) throw std::runtime_error("Empty motion manifest");
    if (configured && !found_default) throw std::runtime_error("Unknown standing playlist default: " + initial);
    standingPlaylist() = std::move(playlist);
    State_WbcTracking::motion = first;
    auto robot = std::make_shared<isaaclab::Articulation>();
    robot->data.joint_pos = first->joint_pos();
    robot->data.joint_vel = first->joint_vel();
    robot->data.root_quat_w = first->base_quat_w();
    robot->data.root_ang_vel_b = robot->data.root_quat_w.conjugate() * first->base_ang_vel_w();
    robot->data.projected_gravity_b = robot->data.root_quat_w.conjugate() * robot->data.GRAVITY_VEC_W;
    isaaclab::ManagerBasedRLEnv environment(deploy, robot);
    robot->data.joint_pos = first->joint_pos();
    robot->data.joint_vel = first->joint_vel();
    environment.reset();
    std::vector<float> targets;
    size_t observation_size = 99;
    if (supermimic) {
        targets = supermimic->step(robot->data, *first);
        observation_size = supermimic->lastHistory().size();
        if (backend == "supermimic" || backend == "instanttrack") observation_size = 99;
    } else {
        isaaclab::OrtRunner policy(resolve_onnx_path(policy_dir).string());
        const auto observations = environment.observation_manager->compute();
        observation_size = observations.at("obs").size();
        const auto actions = policy.act(observations);
        if (actions.size() != 29) throw std::runtime_error("Policy did not produce 29 actions");
        environment.action_manager->process_action(actions);
        targets = environment.action_manager->processed_actions();
    }
    if (targets.size() != 29 || !std::all_of(targets.begin(), targets.end(),
        [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Policy generated invalid processed targets");
    }
    std::cout << "Preflight OK: mode=" << tracking["orientation_observation_mode"].as<std::string>("base")
              << ", clips=" << names.size() << ", obs=" << observation_size
              << ", actions=" << targets.size() << ", dt=" << step_dt
              << ", enable=" << (held_configured ? "held" : "latched") << ", end=" << end_state
              << ", casing_limit=" << safety.max_casing_temperature << "C"
              << ", winding_limit=" << safety.max_winding_temperature << "C"
              << (supermimic ? ", backend=" + backend + (backend == "ddc" ? " history=1 goal=363"
                    : (backend == "supermimic_tracking" ? " history=1 goal=640" : " history=10 goal=730")) : "")
              << " (offline, no DDS initialized)\n";
    State_WbcTracking::motion.reset();
}

}
