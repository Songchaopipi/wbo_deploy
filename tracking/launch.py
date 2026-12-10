#!/usr/bin/env python3
"""Portable selected SuperMimic NWBO tracker launcher."""
import argparse
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT.parent / "native"
BUNDLE = Path(os.environ.get("NWBO_TRACKING_BUNDLE", str(ROOT / "policy"))).resolve()
SCENES = Path(os.environ.get("NWBO_TRACKING_SCENES", str(ROOT / "scenes"))).resolve()
LOGS = Path(os.environ.get("NWBO_TRACKING_LOGS", str(ROOT / "logs"))).resolve()
CONTROLLER = NATIVE / "build/wbc_g1_ctrl"
PARITY = NATIVE / "build/supermimic_tracking_parity"
PLANT = NATIVE / "build-plant/unitree_mujoco_wbc"
MANIFEST = BUNDLE / "bundle_manifest.json"
REPORT = BUNDLE / "params/export_report.json"


def runtime_environment():
    env = os.environ.copy()
    arch = {"x86_64": "x64", "aarch64": "aarch64"}[platform.machine()]
    sdk = Path(env.get("UNITREE_SDK_PREFIX", str(NATIVE / "sdk-local")))
    dirs = [sdk / "lib", NATIVE / "sim2sim/plant/mujoco/lib",
            NATIVE / f"thirdparty/onnxruntime-linux-{arch}-1.22.0/lib",
            Path("/opt/unitree_robotics/lib")]
    inherited = [item for item in env.get("LD_LIBRARY_PATH", "").split(":")
                 if item and "/opt/ros/" not in item]
    env["LD_LIBRARY_PATH"] = ":".join([*(str(item) for item in dirs if item.is_dir()), *inherited])
    return env


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_files():
    manifest = json.loads(MANIFEST.read_text())
    for name, entry in manifest["files"].items():
        file = BUNDLE / name
        if file.is_symlink() or file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"Bundle integrity check failed: {name}")
    return manifest


def config(out, clips, q=None, *, sim=False, standing_playlist=None):
    data = yaml.safe_load((BUNDLE / "controller.yaml").read_text())
    state = data["FSM"]["Wbc_Tracking"]
    for section in (state, data):
        section.update(policy_dir=str(BUNDLE), clips_dir=str(clips), clips_manifest="manifest.yaml")
    if q is not None:
        data["FSM"]["FixStand"]["qs"][-1] = q.tolist()
    if sim:
        state.update(auto_play_on_entry=True, deadman="")
        data["safety"]["require_held_deadman"] = False
        # The simulator is already initialized at the exact selected pose.
        # Use one stationary control step before the policy takes over;
        # the physical hardware profile retains its full interpolation.
        data["FSM"]["FixStand"]["ts"] = [0., .02]
    elif q is not None:
        # Single-reference hardware runs start and finish under the same
        # zero-speed balance policy. The original tracker clips have different
        # initial poses; prepare those separately before starting the actor.
        fsm = data["FSM"]
        standing_dir = NATIVE / "config/policy/holosoma_g1_ppo"
        standing_policy = yaml.safe_load((standing_dir / "policy.yaml").read_text())
        stand = fsm["FixStand"]
        stand["qs"][-1] = standing_policy["default_joint_pos"]
        # Use the standing actor's calibrated arm gains on the low-inertia
        # upper limbs. Keep the position controller's leg and trunk support.
        stand["kp"][15:] = standing_policy["stiffness"][15:]
        stand["kd"][15:] = standing_policy["damping"][15:]
        fsm["_"]["FixStand"]["type"] = "DdcNominalReady"
        fsm["_"]["TrackingPrepare"] = {"id": 4, "type": "DdcNominalReady"}
        fsm["_"]["HolosomaLoco"] = {"id": 5, "type": "DdcNominalReady"}
        balance = dict(standing_policy_dir=str(standing_dir), prepare_from_current_pose=True)
        transitions = {"Passive": "LT + B.on_pressed", "TrackingPrepare": "RT + A"}
        stand.update(balance, hold_nominal_until_manual_start=True,
                     transitions={"Passive": "LT + B.on_pressed", "HolosomaLoco": "LT + left"})
        fsm["TrackingPrepare"] = {
            **balance, "reference_pose": q.tolist(),
            "transitions": {"Passive": "LT + B.on_pressed"},
        }
        fsm["HolosomaLoco"] = {
            **balance, "policy_dir": str(standing_dir), "direct_supported_entry": True,
            "transitions": transitions.copy(),
        }
        state.update(auto_play_on_entry=True, end_state="HolosomaLoco",
                     entry_blend_s=.5, clip_next="", clip_prev="", deadman="")
        if standing_playlist is not None:
            state["standing_playlist"] = standing_playlist
        data["safety"]["require_held_deadman"] = False
    path = out / "controller.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def command(conf, *, sim=False, domain=0, network="lo", preflight=False):
    cmd = [str(CONTROLLER), "--config", str(conf), "--network", network, "--domain-id", str(domain)]
    cmd.append("--sim-reference-start" if sim else "--real-robot")
    cmd.append("--preflight" if preflight else "--log")
    return cmd


def qualify():
    manifest = verify_files()
    report = json.loads(REPORT.read_text())
    fixture = BUNDLE / "validation/native_replay.npz"
    reference = BUNDLE / "motions" / (report["replay"]["case"] + ".npz")
    binary = digest(CONTROLLER)
    result = subprocess.run([str(PARITY), str(BUNDLE), str(reference), str(fixture)],
                            cwd=NATIVE, check=True, capture_output=True, text=True, env=runtime_environment())
    metrics = json.loads(result.stdout.strip().splitlines()[-1])
    keys = ("max_observation_error", "max_goal_error", "max_action_error", "max_target_error")
    if metrics["frames"] < 200 or any(not 0 <= metrics[key] < 1e-4 for key in keys):
        raise ValueError(f"Parity check failed: {metrics}")
    if digest(CONTROLLER) != binary:
        raise ValueError("Controller changed during qualification")
    report["cpp_parity"] = metrics
    # Rebind only the package copy to an actually parity-verified controller.
    # Roll back both metadata files if its offline preflight does not pass.
    old_report, old_manifest = REPORT.read_bytes(), MANIFEST.read_bytes()

    def save():
        REPORT.write_text(json.dumps(report, indent=2) + "\n")
        manifest["files"]["params/export_report.json"] = {"size": REPORT.stat().st_size, "sha256": digest(REPORT)}
        manifest["controller_sha256"] = binary
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    try:
        report["offline_preflight"] = "Pending local binary preflight"
        save()
        with tempfile.TemporaryDirectory() as tmp:
            conf = config(Path(tmp), BUNDLE / "motions")
            result = subprocess.run(command(conf, preflight=True), capture_output=True, text=True,
                                    cwd=NATIVE, env=runtime_environment())
            if result.returncode != 0:
                raise RuntimeError(result.stdout + result.stderr)
            report["offline_preflight"] = next(line for line in result.stdout.splitlines() if "Preflight OK" in line)
        save()
    except BaseException:
        REPORT.write_bytes(old_report)
        MANIFEST.write_bytes(old_manifest)
        raise
    print(json.dumps(metrics, indent=2))
    print(report["offline_preflight"])


def list_clips():
    return yaml.safe_load((BUNDLE / "motions/manifest.yaml").read_text())["clips"]


def selected_entry(name):
    entry = next((clip for clip in list_clips() if clip["name"] == name), None)
    if entry is None:
        raise ValueError(f"Unknown clip: {name}")
    return entry


def motion_library(out, entries, initial):
    motion_dir = out / "motions"
    motion_dir.mkdir()
    for entry in entries:
        filename = entry["file"]
        shutil.copyfile(BUNDLE / "motions" / filename, motion_dir / filename)
    (motion_dir / "manifest.yaml").write_text(yaml.safe_dump(dict(default=initial, clips=entries)))
    files = {f.name: {"sha256": digest(f), "size": f.stat().st_size} for f in motion_dir.iterdir()}
    (motion_dir / "motion_manifest.json").write_text(json.dumps({
        "schema_version": "wbc_motion_library_v1", "files": files}, indent=2))
    return motion_dir


def single_motion_library(out, entry):
    return motion_library(out, [entry], entry["name"])


def run_hardware(args):
    verify_files()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if args.clip:
            entry = selected_entry(args.clip)
            with np.load(BUNDLE / "motions" / entry["file"], allow_pickle=False) as ref:
                q = ref["joint_pos"][0].copy()
            conf = config(out, single_motion_library(out, entry), q=q)
        else:
            conf = config(out, BUNDLE / "motions")
        return subprocess.run(command(conf, network=args.network, preflight=args.mode == "preflight"),
                              cwd=NATIVE, env=runtime_environment()).returncode


def simulate(args):
    if not 1 <= args.domain <= 200:
        raise ValueError("Loopback simulation requires an isolated nonzero DDS domain")
    verify_files()
    entry = selected_entry(args.clip)
    motion = BUNDLE / "motions" / entry["file"]
    scene = SCENES / (args.clip + ".xml")
    with np.load(motion, allow_pickle=False) as ref:
        q = ref["joint_pos"][0].copy()
        duration = len(ref["joint_pos"]) / float(ref["fps"].item())
    out = LOGS / (time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}") / args.clip
    out.mkdir(parents=True, exist_ok=False)
    motion_dir = single_motion_library(out, entry)
    conf = config(out, motion_dir, q=q, sim=True)
    subprocess.run(command(conf, sim=True, domain=args.domain, preflight=True), cwd=NATIVE, check=True, env=runtime_environment())
    plant = [str(PLANT), "--robot", "g1", "--scene", str(scene), "--network", "lo",
             "--domain_id", str(args.domain), "--headless", str(args.headless).lower(),
             "--start_paused", "1", "--auto_start_delay_s", "0", "--camera_track_body", "pelvis"]
    env = runtime_environment()
    env.update(WBC_DDC_PLANT_CSV=str(out / "plant.csv"), WBC_DDC_CONTROLLER_CSV=str(out / "controller.csv"))
    processes = []
    reason = "completed_reference"
    faults = []
    print(f"Loopback simulation, logs: {out}", flush=True)
    with (out / "plant.log").open("w") as plant_log, (out / "controller.log").open("w") as ctrl_log:
        try:
            processes.append(subprocess.Popen(plant, cwd=NATIVE, env=env, stdout=plant_log, stderr=subprocess.STDOUT))
            try:
                simulator_sha = digest(Path(f"/proc/{processes[0].pid}/exe"))
            except OSError:
                simulator_sha = "process_not_available"
            (out / "native_binary.json").write_text(json.dumps({
                "simulator_sha256": simulator_sha, "controller_sha256": digest(CONTROLLER)}))
            time.sleep(.5)
            processes.append(subprocess.Popen(command(conf, sim=True, domain=args.domain), cwd=NATIVE,
                                              env=env, stdout=ctrl_log, stderr=subprocess.STDOUT))
            deadline = time.monotonic() + (args.duration or (duration + 12.))
            while True:
                log = (out / "controller.log").read_text(errors="replace")
                faults = [line for line in log.splitlines() if "Safety stop:" in line and "Process shutdown requested" not in line]
                if faults:
                    reason = "controller_fault"
                    break
                if "Clip completed:" in log and "FSM: Passive" in log.rsplit("Clip completed:", 1)[-1]:
                    break
                if time.monotonic() >= deadline:
                    reason = "timeout"
                    break
                if any(proc.poll() is not None for proc in processes):
                    reason = "unexpected_process_exit"
                    break
                time.sleep(.05)
        except KeyboardInterrupt:
            reason = "operator_stop"
        finally:
            (out / "measurement_end.json").write_text(json.dumps({
                "stop_reason": reason, "faults": faults, "time": time.monotonic()}, indent=2))
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    print(f"Simulation ended: {reason}; logs: {out}", flush=True)
    return 0 if reason in ("completed_reference", "operator_stop") else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("qualify", help="Rerun parity and validate the current native build offline")
    sub.add_parser("list", help="List the reference motions")
    pre = sub.add_parser("preflight", help="Offline hardware-profile inference (no DDS)")
    pre.set_defaults(network="lo")
    pre.add_argument("--clip", help="Prepare a specific verified clip without opening DDS")
    real = sub.add_parser("real")
    real.add_argument("--network", required=True)
    real.add_argument("--clip", help="Prepare a verified clip from its initial pose")
    sim = sub.add_parser("sim")
    sim.add_argument("--clip", default="walk_01")
    sim.add_argument("--headless", action="store_true")
    sim.add_argument("--duration", type=float)
    sim.add_argument("--domain", type=int, default=181)
    args = parser.parse_args()
    if args.mode == "qualify":
        qualify()
        return 0
    if args.mode == "list":
        print("\n".join(clip["name"] for clip in list_clips()))
        return 0
    if args.mode in ("preflight", "real"):
        if args.mode == "real" and args.network in ("lo", ""):
            raise ValueError("Specify the wired robot interface explicitly")
        return run_hardware(args)
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        raise ValueError("--duration must be finite and positive")
    return simulate(args)


if __name__ == "__main__":
    raise SystemExit(main())
