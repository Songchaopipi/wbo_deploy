#include "State_WbcTracking.h"

#include "MotionClipLibrary.h"
#include "standing_playlist.h"
#include "joystick_expr.h"
#include "pd_torque_clip.h"
#include "unitree_articulation.h"
#include "wbc_entry_mode.h"
#include "wbc_mdp_registrations.h"
#include "wbc_tracking_params.h"
#include "wbo_observation_runtime.h"
#include "supermimic_policy.h"
#include "holosoma_policy.h"
#include "isaaclab/algorithms/algorithms.h"

#include <spdlog/spdlog.h>

#include <iomanip>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <unordered_map>

std::shared_ptr<WbcMotionLoader> State_WbcTracking::motion = nullptr;

namespace
{
constexpr const char *kYawReferenceTopic = "rt/wbc/reference_yaw";
constexpr const char *kYawReferenceProtocol = "WBC_YAW_V1";
}

State_WbcTracking::~State_WbcTracking()
{
  exit();
  if (policy_thread.joinable()) policy_thread.join();
}

State_WbcTracking::State_WbcTracking(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
  wbc_deploy::ensure_mdp_registered();

  const auto cfg = param::config["FSM"][state_string];
  const auto& root = param::config;
  safety_cfg_ = wbc_deploy::loadSafetyConfig(root["safety"]);
  end_state_ = cfg["end_state"].as<std::string>("FixStand");
  if (end_state_ != "FixStand" && end_state_ != "Passive" && end_state_ != "Hold"
      && end_state_ != "HolosomaLoco") {
    throw std::runtime_error("WBC end_state must be FixStand, Passive, Hold or HolosomaLoco");
  }
  terminal_hold_s_ = cfg["terminal_hold_s"].as<double>(0.5);
  double terminal_hold_s = terminal_hold_s_;
  terminal_timeout_s_ = cfg["terminal_timeout_s"].as<double>(3.0);
  initial_pose_tolerance_ = cfg["initial_pose_tolerance"].as<float>(0.6f);
  entry_blend_s_ = cfg["entry_blend_s"].as<double>(0.0);
  max_reference_tilt_error_ = cfg["max_reference_tilt_error"].as<float>(0.9f);
  auto_play_on_entry_ = cfg["auto_play_on_entry"].as<bool>(false);
  // Direct entry: the tracker takes over from the measured Holosoma stance and
  // plays from frame zero, as in training. No first-frame approach or settle gate.
  direct_entry_ = cfg["direct_entry"].as<bool>(false);
  terminal_wait_for_stand_ = cfg["terminal_timeout_action"].as<std::string>("stop") == "hold";
  // Immediate handoff: the clip's last tick requests Holosoma, whatever the robot state.
  if (cfg["terminal_handoff"].as<std::string>("guarded") == "immediate") {
    terminal_hold_s = 0.0;
    terminal_wait_for_stand_ = true;
  }
  terminal_hold_s_ = terminal_hold_s;
  terminal_settle_max_s_ = cfg["terminal_settle_max_s"].as<double>(0.0);
  nominal_lifecycle_ = cfg["nominal_lifecycle"].as<bool>(false);
  nominal_handoff_.dwell_s=cfg["nominal_stable_s"].as<double>(.5);
  if(nominal_handoff_.dwell_s<=0 || !std::isfinite(nominal_handoff_.dwell_s))
    throw std::runtime_error("Invalid nominal lifecycle dwell timing");
  if (!std::isfinite(terminal_hold_s_) || terminal_hold_s_ < 0
      || !std::isfinite(terminal_timeout_s_) || terminal_timeout_s_ <= terminal_hold_s_
      || !std::isfinite(initial_pose_tolerance_) || initial_pose_tolerance_ <= 0
      || !std::isfinite(entry_blend_s_) || entry_blend_s_ < 0 || entry_blend_s_ > 2
      || !std::isfinite(max_reference_tilt_error_) || max_reference_tilt_error_ <= 0
      || max_reference_tilt_error_ > 3.141593f) {
    throw std::runtime_error("Invalid WBC terminal timing or initial pose tolerance");
  }
  registered_checks.insert(registered_checks.begin(), {
    [this] { return requested_transition_.load() == FSMStringMap.right.at("FixStand"); },
    FSMStringMap.right.at("FixStand")});
  registered_checks.insert(registered_checks.begin(), {
    [this] { return requested_transition_.load() == FSMStringMap.right.at("Passive"); },
    FSMStringMap.right.at("Passive")});
  if (end_state_ == "HolosomaLoco") {
    const auto fallback = FSMStringMap.right.find("HolosomaLoco");
    if (fallback == FSMStringMap.right.end()) {
      throw std::runtime_error("Holosoma terminal handoff requires an enabled HolosomaLoco FSM");
    }
    registered_checks.insert(registered_checks.begin(), {
      [this, mode=fallback->second] { return requested_transition_.load() == mode; },
      fallback->second});
  }
  auto policy_dir = param::resolve_policy_dir(
    param::config_string(cfg, "policy_dir",
      param::config_string(root, "policy_dir", "config/policy/wbc")));

  YAML::Node deploy;
  const auto backend = cfg["policy_backend"].as<std::string>("wbt");
  prepare_tracking_entry_ = !direct_entry_ && backend == "supermimic_tracking"
      && root["FSM"]["_"]["TrackingPrepare"].IsDefined();
  if (backend == "supermimic" || backend == "instanttrack" || backend == "ddc" || backend == "supermimic_tracking") {
    supermimic_policy_ = std::make_unique<wbc_deploy::SuperMimicPolicy>(policy_dir, backend);
    deploy = supermimic_policy_->deploymentConfig();
    if(nominal_lifecycle_ && !supermimic_policy_->nominalLifecycle())
      throw std::runtime_error("Nominal lifecycle requires a version2 trained DDC checkpoint");
    if (backend == "ddc") spdlog::info("C++ FSM policy backend: ddc, obs=123 history=1 goal=363");
    else if (backend == "supermimic_tracking") spdlog::info("C++ FSM policy backend: {}, obs=93 history=1 goal=640", backend);
    else spdlog::info("C++ FSM policy backend: {}, obs=99 history=10 goal=730", backend);
  } else {
    if (backend != "wbt") throw std::runtime_error("Unknown policy backend: " + backend);
    deploy = wbc_deploy::load_policy_config(policy_dir);
    wbc_deploy::configureWboObservationRuntime(
      deploy["wbc_tracking"], policy_dir / "params");
  }
  const float step_dt = deploy["step_dt"].as<float>();
  std::string anchor_body = "torso_link";
  if (deploy["wbc_tracking"] && deploy["wbc_tracking"]["anchor_body_name"]) {
    anchor_body = deploy["wbc_tracking"]["anchor_body_name"].as<std::string>();
  }

  std::filesystem::path clips_dir = param::config_string(
    cfg, "clips_dir", param::config_string(root, "clips_dir", "config/clips"));
  clips_dir = param::resolve_path_under_proj(clips_dir);

  std::filesystem::path manifest = param::config_string(
    cfg, "clips_manifest", param::config_string(root, "clips_manifest", "manifest.yaml"));
  if (!manifest.is_absolute()) {
    manifest = clips_dir / manifest;
  }

  std::unordered_map<std::string, std::string> pose_clips;
  if (cfg["pose_clips"]) {
    for (const auto& entry : cfg["pose_clips"]) {
      pose_clips[entry.first.as<std::string>()] = entry.second.as<std::string>();
    }
  }

  clip_library_ = std::make_unique<MotionClipLibrary>(
    clips_dir, manifest, step_dt, anchor_body, pose_clips);
  if (supermimic_policy_) for (const auto& clip : clip_library_->clips())
    supermimic_policy_->validateMotionFile(clip.path);
  if (auto_play_on_entry_ && ((wbc_deploy::standingPlaylist().entries.empty() && clip_library_->clips().size() != 1) || !pose_clips.empty())) {
    throw std::runtime_error("auto_play_on_entry requires one reference and no getup/liedown clips");
  }
  motion = clip_library_->loader();

  yaw_reference_publisher_ =
    std::make_unique<unitree::robot::ChannelPublisher<YawReferenceMessage>>(
      kYawReferenceTopic);
  yaw_reference_publisher_->InitChannel();

  auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(
    FSMState::lowstate);

  env = std::make_unique<isaaclab::ManagerBasedRLEnv>(deploy, articulation);
  if (!supermimic_policy_) {
    env->alg = std::make_unique<isaaclab::OrtRunner>(
      wbc_deploy::resolve_onnx_path(policy_dir).string());
  }

  const std::string clip_next_expr = cfg["clip_next"].as<std::string>("RT + right.on_pressed");
  const std::string clip_prev_expr = cfg["clip_prev"].as<std::string>("RT + left.on_pressed");
  const std::string clip_play_expr = cfg["clip_play"].as<std::string>("A.on_pressed");
  const std::string clip_getup_expr = cfg["clip_getup"].as<std::string>("up.on_pressed");
  const std::string clip_liedown_expr = cfg["clip_liedown"].as<std::string>("down.on_pressed");
  clip_next_fn_ = compileJoystickExpr(clip_next_expr);
  clip_prev_fn_ = compileJoystickExpr(clip_prev_expr);
  clip_play_fn_ = compileJoystickExpr(clip_play_expr);
  clip_getup_fn_ = compileJoystickExpr(clip_getup_expr);
  clip_liedown_fn_ = compileJoystickExpr(clip_liedown_expr);
  clip_stop_fn_ = compileJoystickExpr(cfg["clip_stop"].as<std::string>("X.on_pressed"));
  deadman_fn_ = compileJoystickExpr(cfg["deadman"].as<std::string>(""));

  pd_torque_clip_ = wbc_deploy::load_pd_torque_clip_config(
    cfg, env->robot->data.joint_ids_map.size());

  time_range_[0] = cfg["time_start"] ? cfg["time_start"].as<float>() : 0.0f;
  syncPlaybackEndToMotion();
}

void State_WbcTracking::syncPlaybackEndToMotion()
{
  if (!motion) {
    return;
  }
  time_range_[1] = motion->duration;
}

void State_WbcTracking::applyMotionLoader(bool reset_env)
{
  motion = clip_library_->loader();
  ++yaw_reference_revision_;
  syncPlaybackEndToMotion();
  beginClipPlayback();
  if (reset_env) {
    env->reset();
    if (supermimic_policy_) supermimic_policy_->reset();
    clip_library_->resetPlayback(env->robot->data, time_range_[0]);
    if (supermimic_policy_) supermimic_policy_->alignHeading(env->robot->data,*motion);
    checkInitialPose();
  }
  spdlog::info("Playing motion clip: {}", clip_library_->currentName());
}

void State_WbcTracking::beginClipPlayback()
{
  approach_frames_ = 0;
  check_after_approach_ = false;
  nominal_handoff_.reset();nominal_handoff_logged_=false;
  telemetry_finished_=false;telemetry_nominal_=false;telemetry_frame_=0;
  clip_playback_active_ = true;
  awaiting_clip_select_ = false;
  playback_finished_ = false;
  was_playback_finished_ = false;
  terminal_started_ = 0.0;
  tilt_error_started_ = 0.0;
  if (motion) motion->set_hold(false);
}

void State_WbcTracking::pauseClipPlayback(float frozen_time)
{
  clip_playback_active_ = false;
  frozen_playback_time_ = frozen_time;
  if (motion) {
    motion->update(frozen_time);
    motion->set_hold(true);
  }
}

void State_WbcTracking::enterClipSelectMode(float frozen_time)
{
  awaiting_clip_select_ = true;
  pauseClipPlayback(frozen_time);
  playback_finished_ = false;
  was_playback_finished_ = false;
  spdlog::info(
    "Select clip with RT + D-pad left/right, play {} with A",
    clip_library_->selectedBrowsableName());
}

float State_WbcTracking::currentPlaybackTime() const
{
  if (clip_playback_active_) {
    const float elapsed = (static_cast<float>(env->episode_length) - approach_frames_) * env->step_dt;
    return time_range_[0] + (check_after_approach_ ? std::min(0.f, elapsed) : elapsed);
  }
  return frozen_playback_time_;
}

bool State_WbcTracking::isPlaybackFinished() const
{
  if (!clip_playback_active_) {
    return false;
  }
  return currentPlaybackTime() >= time_range_[1] - env->step_dt * 0.5f;
}

void State_WbcTracking::handleClipSwitch()
{
  if (!clip_library_ || !FSMState::lowstate) {
    return;
  }

  const auto& joy = *policy_joystick_;

  was_playback_finished_ = playback_finished_;
  playback_finished_ = isPlaybackFinished();

  if (playback_finished_ && !was_playback_finished_) {
    const auto ref_dq = motion->terminal_joint_vel();
    const auto ref_lv = motion->terminal_anchor_lin_vel_w();
    const auto ref_av = motion->terminal_anchor_ang_vel_w();
    terminal_reference_stationary_ = wbc_deploy::referenceIsStationary(
      std::vector<float>(ref_dq.data(), ref_dq.data() + ref_dq.size()),
      {ref_lv.x(), ref_lv.y(), ref_lv.z()}, {ref_av.x(), ref_av.y(), ref_av.z()}, safety_cfg_);
    {
      const Eigen::Quaternionf q = motion->terminal_anchor_quat_w();
      const float yaw = std::atan2(2.f * (q.w() * q.z() + q.x() * q.y()), 1.f - 2.f * (q.y() * q.y() + q.z() * q.z()));
      auto& hint = wbc_deploy::handoffHint();
      hint.vx = std::cos(yaw) * ref_lv.x() + std::sin(yaw) * ref_lv.y();
      hint.vy = -std::sin(yaw) * ref_lv.x() + std::cos(yaw) * ref_lv.y();
      hint.wz = ref_av.z();
      hint.valid = true;
    }
    terminal_started_ = wbc_deploy::monotonicSeconds();
    telemetry_finished_=true;
    terminal_stable_since_ = 0.0;
    pauseClipPlayback(time_range_[1]);
    if (end_state_ == "Hold") {
      spdlog::info("Clip completed: holding final reference with policy active; L2+B stops");
    } else {
      spdlog::info("Clip completed: bounded terminal hold, then guarded {}", end_state_);
    }
    const auto kind = clip_library_->currentKind();
    if (kind == MotionClipLibrary::ClipKind::PoseGetup) {
      robot_is_up_ = true;
      return;
    }
    if (kind == MotionClipLibrary::ClipKind::PoseLiedown) {
      robot_is_up_ = false;
      pauseClipPlayback(time_range_[1]);
      spdlog::info("Liedown finished — robot is down");
      return;
    }
    if (kind == MotionClipLibrary::ClipKind::Browsable) {
      return;
    }
  }

  if (terminal_started_ > 0.0) return;
  if (clip_stop_fn_ && clip_stop_fn_(joy)) {
    if (clip_playback_active_) {
      spdlog::info("Soft stop requested: completing current clip before terminal handoff");
    } else {
      terminal_reference_stationary_ = true;
      terminal_started_ = wbc_deploy::monotonicSeconds();
    }
    return;
  }

  if (!robot_is_up_) {
    if (!clip_playback_active_ && clip_getup_fn_ && clip_getup_fn_(joy)) {
      if (clip_library_->selectPoseClip("getup")) {
        applyMotionLoader(true);
      }
    }
    return;
  }

  if (clip_liedown_fn_ && clip_liedown_fn_(joy)
      && (awaiting_clip_select_ || playback_finished_)) {
    if (clip_library_->selectPoseClip("liedown")) {
      applyMotionLoader(true);
    }
    return;
  }

  if (awaiting_clip_select_) {
    if (clip_next_fn_ && clip_next_fn_(joy)) {
      clip_library_->browseNextSelected();
      return;
    }
    if (clip_prev_fn_ && clip_prev_fn_(joy)) {
      clip_library_->browsePrevSelected();
      return;
    }
    if (clip_play_fn_ && clip_play_fn_(joy)) {
      if (clip_library_->activateSelectedBrowsable()) {
        applyMotionLoader(true);
      }
    }
  }
}

void State_WbcTracking::enter()
{
  entry_buttons_blocked_ = true;
  if (!worker_finished_.load()) {
    requested_transition_.store(FSMStringMap.right.at("Passive"));
    spdlog::error("Previous policy worker is still busy; WBC re-entry refused");
    return;
  }
  if (policy_thread.joinable()) policy_thread.join();
  requested_transition_.store(0);
  terminal_started_ = 0.0;
  {
    std::lock_guard<std::mutex> lock(command_mtx_);
    command_targets_.clear();
    joystick_events_.clear();
    worker_error_.clear();
    last_command_time_ = 0.0;
    command_uses_policy_gains_ = false;
    policy_started_time_ = wbc_deploy::monotonicSeconds();
  }
  ++yaw_reference_revision_;
  selection_hold_targets_.clear();
  selection_hold_stiffness_.clear();
  selection_hold_damping_.clear();
  for (const int motor : env->robot->data.joint_ids_map) {
    // Preserve the support-producing PD error, not just the measured pose.
    selection_hold_targets_.push_back(lowcmd->msg_.motor_cmd()[motor].q());
  }
  for (size_t i = 0; i < env->robot->data.joint_stiffness.size(); ++i) {
    selection_hold_stiffness_.push_back(lowcmd->msg_.motor_cmd()[i].kp());
    selection_hold_damping_.push_back(lowcmd->msg_.motor_cmd()[i].kd());
    lowcmd->msg_.motor_cmd()[i].dq() = 0;
    lowcmd->msg_.motor_cmd()[i].tau() = 0;
  }

  motion = clip_library_->loader();
  if (wbc_deploy::pendingWbcEntryMode() == wbc_deploy::WbcEntryMode::FromFloor) {
    if (!clip_library_->selectPoseClip("getup")) {
      throw std::runtime_error("Failed to load getup pose clip on WBC entry");
    } else {
      motion = clip_library_->loader();
    }
    robot_is_up_ = false;
    awaiting_clip_select_ = false;
    clip_playback_active_ = true;
    wbc_deploy::pendingWbcEntryMode() = wbc_deploy::WbcEntryMode::Standing;
    spdlog::info("WBC tracking started from floor — playing getup");
  } else {
    const auto& playlist = wbc_deploy::standingPlaylist();
    const bool activated = playlist.entries.empty() ? clip_library_->activateSelectedBrowsable()
        : clip_library_->activatePrepared(playlist.selected, playlist.current().motion);
    if (!activated) {
      throw std::runtime_error("No selected standing clip is available");
    }
    motion = clip_library_->loader();
    robot_is_up_ = true;
    if (auto_play_on_entry_) {
      beginClipPlayback();
      spdlog::info("WBC single-reference auto-play armed: {} (no extra A press)",
                   clip_library_->selectedBrowsableName());
    } else {
      enterClipSelectMode(0.0f);
      spdlog::info("WBC tracking ready — selected clip: {}",
                   clip_library_->selectedBrowsableName());
    }
  }

  syncPlaybackEndToMotion();
  if (clip_playback_active_) {
    playback_finished_ = false;
    was_playback_finished_ = false;
  }
  policy_thread_running = true;
  worker_finished_ = false;
  policy_thread = std::thread([this] {
    using clock = std::chrono::steady_clock;
    const auto dt = std::chrono::duration_cast<clock::duration>(
      std::chrono::duration<double>(env->step_dt));

    auto sleep_till = clock::now() + dt;
    try {
    {
      std::lock_guard<std::mutex> lock(tracking_mtx_);
      env->robot->update();
      env->reset();
      if (supermimic_policy_) supermimic_policy_->reset();
      if (nominal_lifecycle_ && supermimic_policy_ && selection_hold_targets_.size()==29)
        supermimic_policy_->recordExecutedTargets(selection_hold_targets_);
      clip_library_->resetPlayback(env->robot->data, currentPlaybackTime());
      if (supermimic_policy_) supermimic_policy_->alignHeading(env->robot->data,*motion);
      if (clip_playback_active_) {
        const auto& measured = env->robot->data;
        const auto first = motion->joint_pos();
        if (prepare_tracking_entry_ && auto_play_on_entry_ && time_range_[0] == 0.0f) {
          if (first.size() != measured.joint_pos.size() || !measured.joint_pos.allFinite())
            throw std::runtime_error("Invalid joint measurements for first-frame preparation");
          const float error = (first - measured.joint_pos).cwiseAbs().maxCoeff();
          const float seconds = std::clamp(2.0f * error, 1.5f, 6.0f);
          const int ramp_frames = static_cast<int>(std::ceil(seconds / env->step_dt));
          approach_frames_ = motion->startTrackingApproach(measured, ramp_frames);
          check_after_approach_ = true;
          entry_steady_since_ = entry_last_sample_ = entry_last_log_ = 0.;
          entry_steady_samples_ = 0;
          entry_deadline_ = wbc_deploy::monotonicSeconds() + approach_frames_ * env->step_dt + 5.;
          if (motion->preparationFrames())
            spdlog::info("Tracker: playing {} verified preparation frames before measured first-frame settle", motion->preparationFrames());
          telemetry_frame_ = -1;
          spdlog::info("Tracker: approaching first frame with all joints, initial error={:.3f} rad over {:.2f}s; holding motion preview at frame zero until settled", error, seconds);
        } else {
          checkInitialPose();
        }
        if (auto_play_on_entry_ && !check_after_approach_) spdlog::info("Playing motion clip: {} (auto-play)", clip_library_->currentName());
      }
      motion->set_hold(!clip_playback_active_);
    }

    while (policy_thread_running) {
      {
        std::lock_guard<std::mutex> lock(command_mtx_);
        policy_joystick_ = std::make_unique<unitree::common::UnitreeJoystick>();
        if (!joystick_events_.empty()) {
          policy_joystick_ = std::make_unique<unitree::common::UnitreeJoystick>(joystick_events_.front());
          joystick_events_.pop_front();
        }
      }
      {
        std::lock_guard<std::mutex> lock(tracking_mtx_);
        env->robot->update();
        handleClipSwitch();
        checkTerminalState();
        // A requested handoff can be blocked by the receiving state's
        // measured-pose guard. Keep producing fresh commands until the FSM
        // actually accepts it and calls exit().
        if (requested_transition_.load() != 0 && !standingHandoffPending()) break;
        if (awaiting_clip_select_ && !clip_playback_active_) {
          // Clip selection must not run the policy on an untrained frozen reference.
          std::lock_guard<std::mutex> output_lock(command_mtx_);
          command_targets_ = selection_hold_targets_;
          command_uses_policy_gains_ = false;
          last_command_time_ = wbc_deploy::monotonicSeconds();
        } else {
        motion->update(currentPlaybackTime());
        if (check_after_approach_) checkTrackingEntry(wbc_deploy::monotonicSeconds());
        telemetry_frame_ = check_after_approach_ ? -1 : motion->frame;
        const auto reference_gravity = motion->base_quat_w().conjugate() * Eigen::Vector3f(0, 0, -1);
        const float tilt_error = std::acos(std::clamp(
          reference_gravity.dot(env->robot->data.projected_gravity_b), -1.0f, 1.0f));
        if (tilt_error > max_reference_tilt_error_) {
          if (tilt_error_started_ == 0.0) tilt_error_started_ = wbc_deploy::monotonicSeconds();
          if (wbc_deploy::monotonicSeconds() - tilt_error_started_ > 0.15) {
            throw std::runtime_error("Robot pelvis tilt deviates excessively from the motion reference");
          }
        } else {
          tilt_error_started_ = 0.0;
        }
        publishYawReference();
        std::vector<float> targets;
        if (supermimic_policy_) {
          targets = supermimic_policy_->step(env->robot->data, *motion);
          ++env->episode_length;
          if (env->episode_length % 50 == 0) {
            spdlog::info("History/goal C++ frame={} hold={} dq_max={:.5f}", motion->frame,
                motion->holding(), env->robot->data.joint_vel.cwiseAbs().maxCoeff());
          }
        } else {
          env->step();
          targets = env->action_manager->processed_actions();
        }
        if (std::getenv("WBC_SIM2SIM_TRACE") && env->episode_length <= 25) {
          std::ostringstream trace;
          trace << "[state-trace] step=" << env->episode_length << " tilt=" << tilt_error << " q=";
          for (const float value : env->robot->data.joint_pos) trace << value << ',';
          trace << " dq=";
          for (const float value : env->robot->data.joint_vel) trace << value << ',';
          trace << " target=";
          for (const float value : targets) trace << value << ',';
          std::cerr << trace.str() << std::endl;
        }
        if (targets.size() != 29 || !std::all_of(targets.begin(), targets.end(),
            [](float value) { return std::isfinite(value); })) {
          throw std::runtime_error("Invalid processed policy targets");
        }
        if(nominal_lifecycle_ && nominal_handoff_.ready()) {
          const auto qs=param::config["FSM"]["FixStand"]["qs"];
          targets=nominal_handoff_.target(targets,qs[qs.size()-1].as<std::vector<float>>(),env->step_dt);
          supermimic_policy_->recordExecutedTargets(targets);
          telemetry_nominal_=nominal_handoff_.nominalControl();
          if(nominal_handoff_.nominalControl() && !nominal_handoff_logged_) {
            spdlog::info("NominalStand: all29 measured pose settled; nominal-goal actor remains active with support PD residual and IMU/posture guard");
            nominal_handoff_logged_=true;
          }
        }
        {
          std::lock_guard<std::mutex> output_lock(command_mtx_);
          command_targets_ = targets;
          command_uses_policy_gains_ = true;
          last_command_time_ = wbc_deploy::monotonicSeconds();
        }
        }
      }
      std::this_thread::sleep_until(sleep_till);
      sleep_till += dt;
      if (sleep_till < clock::now()) sleep_till = clock::now() + dt;
    }
    } catch (const std::exception& error) {
      std::lock_guard<std::mutex> lock(command_mtx_);
      worker_error_ = error.what();
    } catch (...) {
      std::lock_guard<std::mutex> lock(command_mtx_);
      worker_error_ = "Unknown policy worker exception";
    }
    policy_thread_running = false;
    worker_finished_ = true;
  });
}

void State_WbcTracking::exit()
{
  policy_thread_running = false;
}

bool State_WbcTracking::standingHandoffPending() const
{
  return end_state_ == "HolosomaLoco"
      && requested_transition_.load() == FSMStringMap.right.at("HolosomaLoco");
}

bool State_WbcTracking::canEnterFrom(const std::string& source)
{
  return worker_finished_.load() && (wbc_deploy::standingPlaylist().entries.empty() || source == "TrackingPrepare"
      || (direct_entry_ && source == "HolosomaLoco"));
}

bool State_WbcTracking::canExitTo(const std::string& target)
{
  if (target != "HolosomaLoco") return true;
  std::lock_guard<std::mutex> lock(command_mtx_);
  if (!worker_error_.empty()) throw std::runtime_error(worker_error_);
  if (last_command_time_ != 0 && !wbc_deploy::ageIsFresh(
      wbc_deploy::monotonicSeconds(), last_command_time_, safety_cfg_.policy_timeout_s)) {
    throw std::runtime_error("Tracking policy command watchdog expired during handover");
  }
  return last_command_time_ != 0 && command_uses_policy_gains_;
}

void State_WbcTracking::publishYawReference()
{
  if (!yaw_reference_publisher_ || !motion) {
    return;
  }

  const Eigen::Quaternionf q = motion->anchor_quat_w().normalized();
  std::ostringstream payload;
  payload << kYawReferenceProtocol << ' '
          << ++yaw_reference_sequence_ << ' '
          << yaw_reference_revision_ << ' '
          << ((clip_playback_active_ || (end_state_ == "Hold" && terminal_started_ > 0.0)) ? 1 : 0) << ' '
          << std::setprecision(9)
          << q.w() << ' ' << q.x() << ' ' << q.y() << ' ' << q.z();

  YawReferenceMessage message;
  message.data(payload.str());
  yaw_reference_publisher_->Write(message);
}

void State_WbcTracking::run()
{
  if (deadman_fn_ && !deadman_fn_(FSMState::lowstate->joystick)) {
    throw std::runtime_error("Operator deadman button released");
  }
  std::vector<float> q_cmd;
  bool use_policy_gains = false;
  {
    std::lock_guard<std::mutex> lock(command_mtx_);
    const auto& joystick = FSMState::lowstate->joystick;
    if (!joystick.A.pressed && !joystick.Y.pressed) entry_buttons_blocked_ = false;
    const auto triggered = [&joystick](const auto& function) { return function && function(joystick); };
    if (!entry_buttons_blocked_ && (triggered(clip_next_fn_) || triggered(clip_prev_fn_) || triggered(clip_play_fn_)
         || triggered(clip_getup_fn_) || triggered(clip_liedown_fn_) || triggered(clip_stop_fn_))
        && joystick_events_.size() < 16) {
      joystick_events_.push_back(joystick);
    }
    if (!worker_error_.empty()) throw std::runtime_error(worker_error_);
    if (requested_transition_.load() != 0 && !standingHandoffPending()) return;
    const double now = wbc_deploy::monotonicSeconds();
    if (last_command_time_ == 0.0) {
      if (now - policy_started_time_ > safety_cfg_.policy_startup_timeout_s) {
        throw std::runtime_error("Policy startup deadline exceeded");
      }
      return;
    }
    if (!wbc_deploy::ageIsFresh(now, last_command_time_, safety_cfg_.policy_timeout_s)) {
      throw std::runtime_error("Policy command watchdog expired");
    }
    q_cmd = command_targets_;
    use_policy_gains = command_uses_policy_gains_;
  }
  auto stiffness = use_policy_gains ? env->robot->data.joint_stiffness : selection_hold_stiffness_;
  auto damping = use_policy_gains ? env->robot->data.joint_damping : selection_hold_damping_;
  if (use_policy_gains && entry_blend_s_ > 0) {
    const float alpha = static_cast<float>(std::clamp(
        (wbc_deploy::monotonicSeconds() - policy_started_time_) / entry_blend_s_, 0.0, 1.0));
    for (size_t i = 0; i < q_cmd.size(); ++i) {
      q_cmd[i] = selection_hold_targets_[i] + alpha * (q_cmd[i] - selection_hold_targets_[i]);
      stiffness[i] = selection_hold_stiffness_[i] + alpha * (stiffness[i] - selection_hold_stiffness_[i]);
      damping[i] = selection_hold_damping_[i] + alpha * (damping[i] - selection_hold_damping_[i]);
    }
  }
  for (size_t i = 0; i < q_cmd.size(); ++i) {
    lowcmd->msg_.motor_cmd()[i].kp() = stiffness[i];
    lowcmd->msg_.motor_cmd()[i].kd() = damping[i];
  }

  if (pd_torque_clip_.enabled && FSMState::lowstate) {
    std::vector<float> q_cur(q_cmd.size());
    std::vector<float> dq_cur(q_cmd.size());
    {
      std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
      for (size_t i = 0; i < q_cmd.size(); ++i) {
        const int motor = env->robot->data.joint_ids_map[i];
        q_cur[i] = FSMState::lowstate->msg_.motor_state()[motor].q();
        dq_cur[i] = FSMState::lowstate->msg_.motor_state()[motor].dq();
      }
    }
    wbc_deploy::clip_pd_torque_positions(
      q_cmd,
      q_cur,
      dq_cur,
      stiffness,
      damping,
      pd_torque_clip_);
  }

  for (size_t i = 0; i < env->robot->data.joint_ids_map.size(); ++i) {
    lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = q_cmd[i];
  }
}

void State_WbcTracking::checkTrackingEntry(double now)
{
  const auto& data = env->robot->data;
  if (!data.joint_pos.allFinite() || !data.joint_vel.allFinite() || !data.root_ang_vel_b.allFinite()
      || !data.root_quat_w.coeffs().allFinite())
    throw std::runtime_error("Nonfinite measured first-frame preparation state");
  const auto first = motion->sampleFrame(0, true);
  const Eigen::VectorXf error = (first.joint_position - data.joint_pos).cwiseAbs();
  Eigen::Index worst = 0;
  const float maximum = error.maxCoeff(&worst);
  const float rms = std::sqrt(error.squaredNorm() / error.size());
  const float orientation = first.quaternion.angularDistance(data.root_quat_w);
  const float speed = data.joint_vel.cwiseAbs().maxCoeff();
  const float gyro = data.root_ang_vel_b.norm();
  const float feet_error = motion->entryFootSeparationError(data);
  const float max_joint_error = std::min(initial_pose_tolerance_, .25f);
  const bool at_target = env->episode_length >= approach_frames_;
  const bool steady = at_target && maximum <= max_joint_error && rms <= .12f
      && orientation <= std::min(max_reference_tilt_error_, .25f)
      && speed <= .6f && gyro <= .3f && feet_error <= .08f;
  // Require contiguous 50 Hz observations; a scheduling stall cannot earn dwell time.
  if (!steady || now - entry_last_sample_ > 3. * env->step_dt) {
    entry_steady_since_ = 0.;
    entry_steady_samples_ = 0;
  }
  entry_last_sample_ = now;
  if (steady) {
    if (entry_steady_samples_++ == 0) entry_steady_since_ = now;
  }
  const double dwell = entry_steady_samples_ ? now - entry_steady_since_ : 0.;
  if (now - entry_last_log_ >= .5 || now >= entry_deadline_) {
    spdlog::info("Tracker first-frame settle {} phase={} worst_joint={} max={:.3f}/{:.3f} rms={:.3f}/0.120 orientation={:.3f}/{:.3f} dq_max={:.3f}/0.600 gyro={:.3f}/0.300 foot_xy_error={:.3f}m foot_check={} dwell={:.2f}/0.35",
        clip_library_->currentName(), at_target ? "hold" : "approach", worst, maximum, max_joint_error,
        rms, orientation, std::min(max_reference_tilt_error_, .25f), speed, gyro, feet_error, motion->preparationFrames() > 0, dwell);
    entry_last_log_ = now;
  }
  if (now >= entry_deadline_)
    throw std::runtime_error("Tracker first frame did not settle before entry deadline: " + clip_library_->currentName());
  if (dwell >= .35 && entry_steady_samples_ >= 18) {
    checkInitialPose();
    motion->finishTrackingApproach();
    approach_frames_ = env->episode_length;
    check_after_approach_ = false;
    spdlog::info("Playing motion clip: {} (after measured first-frame settle: dwell={:.2f}s samples={} worst_joint={} max={:.3f} rms={:.3f} orientation={:.3f} dq_max={:.3f} gyro={:.3f})",
        clip_library_->currentName(), dwell, entry_steady_samples_, worst, maximum, rms, orientation, speed, gyro);
  }
}

void State_WbcTracking::checkInitialPose()
{
  const auto reference = motion->joint_pos();
  const auto actual = env->robot->data.joint_pos;
  if (reference.size() != actual.size()) {
    throw std::runtime_error("Clip start pose is incompatible with current joints; prepare the pose before playback");
  }
  Eigen::Index joint = 0;
  const float maximum_error = (reference - actual).cwiseAbs().maxCoeff(&joint);
  if (direct_entry_) {
    spdlog::info("Direct entry from measured stance: max joint error to frame zero {:.3f} rad (joint {})",
                 maximum_error, joint);
  } else if (maximum_error > initial_pose_tolerance_) {
    std::ostringstream message;
    message << "Clip start pose is incompatible with current joints; joint=" << joint
            << " actual=" << actual[joint] << " reference=" << reference[joint]
            << " error=" << maximum_error << " limit=" << initial_pose_tolerance_
            << "; prepare the pose before playback";
    throw std::runtime_error(message.str());
  }
  const auto reference_gravity = motion->base_quat_w().conjugate() * Eigen::Vector3f(0, 0, -1);
  const float tilt_error = std::acos(std::clamp(
    reference_gravity.dot(env->robot->data.projected_gravity_b), -1.0f, 1.0f));
  if (!std::isfinite(tilt_error) || tilt_error > max_reference_tilt_error_) {
    throw std::runtime_error("Clip start pelvis orientation is incompatible with the robot");
  }
}

void State_WbcTracking::checkTerminalState()
{
  if (terminal_started_ == 0.0) return;
  if (end_state_ == "HolosomaLoco") {
    const double elapsed = wbc_deploy::monotonicSeconds() - terminal_started_;
    // Optional bounded settle: request as soon as the body is calm, and at the
    // latest after terminal_settle_max_s, whatever the state.
    bool calm = true;
    if (terminal_settle_max_s_ > 0. && elapsed < terminal_settle_max_s_) {
      const auto& d = env->robot->data;
      calm = d.root_ang_vel_b.norm() < 1.0f && d.joint_vel.cwiseAbs().maxCoeff() < 2.0f;
    }
    if (elapsed >= terminal_hold_s_ && calm) {
      requested_transition_.store(FSMStringMap.right.at("HolosomaLoco"));
    }
    if (elapsed >= terminal_timeout_s_) {
      if (!terminal_wait_for_stand_)
        throw std::runtime_error("Terminal handoff to the standing actor did not become admissible");
      // Keep the tracker balancing on the final frame until Holosoma accepts.
      const double now = wbc_deploy::monotonicSeconds();
      if (now - terminal_wait_logged_ >= 1.) {
        spdlog::warn("Terminal handoff waiting {:.1f}s: tracker holds the final frame until Holosoma accepts", elapsed);
        terminal_wait_logged_ = now;
      }
    }
    return;
  }
  if(nominal_lifecycle_) {
    if(!terminal_reference_stationary_)throw std::runtime_error("Nominal lifecycle endpoint has nonzero reference rates");
    const auto& d=env->robot->data;const auto qs=param::config["FSM"]["FixStand"]["qs"];
    const auto q=d.root_quat_w;
    nominal_handoff_.update(
      std::vector<float>(d.joint_pos.data(),d.joint_pos.data()+d.joint_pos.size()),
      std::vector<float>(d.joint_vel.data(),d.joint_vel.data()+d.joint_vel.size()),
      {d.root_ang_vel_b.x(),d.root_ang_vel_b.y(),d.root_ang_vel_b.z()},
      {q.w(),q.x(),q.y(),q.z()},qs[qs.size()-1].as<std::vector<float>>(),
      supermimic_policy_->bilateralSupportEstimate(d),true,env->step_dt);
    telemetry_nominal_=nominal_handoff_.ready();
    // Waiting for normal completion is not a safety fault. The actor continues
    // closed-loop standing until the measured gate permits the smooth handoff.
    return;
  }
  if (end_state_ == "Hold") {
    const bool ddc = param::config["FSM"]["Wbc_Tracking"]["policy_backend"].as<std::string>("wbt") == "ddc";
    if (!terminal_reference_stationary_ && (!param::simulation_reference_start || ddc)) {
      throw std::runtime_error("Final-reference Hold requires a stationary reference endpoint");
    }
    return;
  }
  const double now = wbc_deploy::monotonicSeconds();
  const double elapsed = now - terminal_started_;
  if (elapsed < terminal_hold_s_) return;
  if (end_state_ == "Passive" || !robot_is_up_) {
    requested_transition_.store(FSMStringMap.right.at("Passive"));
    return;
  }
  const auto& data = env->robot->data;
  const auto quat = data.root_quat_w;
  const auto stand_q = param::config["FSM"]["FixStand"]["qs"];
  const auto target = stand_q[stand_q.size() - 1].as<std::vector<float>>();
  const bool settled = terminal_reference_stationary_
    && data.root_ang_vel_b.allFinite()
    && data.root_ang_vel_b.norm() <= safety_cfg_.terminal_anchor_angular_velocity
    && wbc_deploy::canReturnToStand(
    {quat.w(), quat.x(), quat.y(), quat.z()},
    std::vector<float>(data.joint_vel.data(), data.joint_vel.data() + data.joint_vel.size()),
    std::vector<float>(data.joint_pos.data(), data.joint_pos.data() + data.joint_pos.size()),
    target, safety_cfg_);
  if (settled) {
    if (terminal_stable_since_ == 0.0) terminal_stable_since_ = now;
    if (now - terminal_stable_since_ >= 0.2) {
      requested_transition_.store(FSMStringMap.right.at("FixStand"));
      return;
    }
  } else {
    terminal_stable_since_ = 0.0;
  }
  if (elapsed >= terminal_timeout_s_) {
    throw std::runtime_error("Terminal handoff failed: reference or robot is not settled for FixStand");
  }
}
