"""List, preflight or run motions from the frozen NWBO release."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

RELEASE = Path(__file__).resolve().parent
os.environ.setdefault("NWBO_TRACKING_BUNDLE", str(RELEASE / "policy"))
sys.path.insert(0, str(RELEASE.parent))
import launch

launch.CONTROLLER = launch.NATIVE / os.environ.get("NWBO_TRACKING_CONTROLLER", "build/wbc_g1_ctrl")
# A standing initial scene: the loopback run starts from rest like the robot does.
STANDING_SCENE = launch.SCENES / "walk_01.xml"


def direct_entry(path, *, sim=False):
    """Holosoma stance -> tracker at frame zero, as the v4 tracker was trained.

    R2+A in Holosoma enters tracking directly. The tracker takes over with its own
    gains from the measured stance (no first-frame preparation, no settle gate, no
    joint-proximity rejection). After the clip Holosoma always takes over: as soon as
    the body is calm, and at the latest 1 s after the last frame whatever the state,
    with a 0.5 s gain blend. Holosoma accepts this handoff unconditionally.
    """
    data = yaml.safe_load(path.read_text())
    fsm = data["FSM"]
    tracking = fsm["Wbc_Tracking"]
    tracking.update(direct_entry=True, entry_blend_s=0.0, terminal_timeout_action="hold",
                    terminal_handoff="immediate")
    # The last clip tick hands over to Holosoma whatever the robot state.
    fsm["HolosomaLoco"].update(accept_from_tracking=True,
                               entry_blend_s=float(os.environ.get("NWBO_HOLOSOMA_BLEND_S", 0.5)),
                               entry_step_s=float(os.environ.get("NWBO_HOLOSOMA_STEP_S", 0.0)))
    tracking["terminal_settle_max_s"] = float(os.environ.get("NWBO_TERMINAL_SETTLE_S", 1.0))
    holosoma = fsm["HolosomaLoco"]["transitions"]
    holosoma.pop("TrackingPrepare", None)
    holosoma["Wbc_Tracking"] = "RT + A"
    if sim:
        # No hoist in loopback: Holosoma takes the robot from Passive instead of the
        # position-controlled nominal hold (on hardware that step hangs on the hoist).
        fsm["FixStand"].update(hold_nominal_until_manual_start=False, direct_supported_entry=True)
        data["simulation_initial_state"] = "HolosomaLoco"
        data["simulation_track_after_holosoma_s"] = 2.0
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def hardware_config(out, clip, playlist):
    if playlist:
        return playlist_config(out, playlist, clip)
    entry = launch.selected_entry(clip)
    with np.load(launch.BUNDLE / "motions" / entry["file"], allow_pickle=False) as ref:
        q = ref["joint_pos"][0].copy()
    return launch.config(out, launch.single_motion_library(out, entry), q=q)


def simulate(args):
    """Loopback MuJoCo with the hardware profile: Passive -> FixStand -> Holosoma -> tracking -> Holosoma."""
    launch.verify_files()
    entry = launch.selected_entry(args.clip)
    with np.load(launch.BUNDLE / "motions" / entry["file"], allow_pickle=False) as ref:
        duration = len(ref["joint_pos"]) / float(ref["fps"].item())
    out = launch.LOGS / "direct_entry" / (time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}") / args.clip
    out.mkdir(parents=True, exist_ok=True)
    conf = direct_entry(hardware_config(out, args.clip, None), sim=True)
    env = launch.runtime_environment()
    subprocess.run(launch.command(conf, sim=True, domain=args.domain, preflight=True), cwd=launch.NATIVE,
                   check=True, env=env, stdout=subprocess.DEVNULL)
    plant = [str(launch.PLANT), "--robot", "g1", "--scene", str(args.scene.resolve()), "--network", "lo",
             "--domain_id", str(args.domain), "--headless", "false" if args.gui else "true", "--start_paused", "1",
             "--auto_start_delay_s", "0", "--camera_track_body", "pelvis"]
    env.update(WBC_DDC_PLANT_CSV=str(out / "plant.csv"), WBC_DDC_CONTROLLER_CSV=str(out / "controller.csv"))
    reason, processes = "timeout", []
    with (out / "plant.log").open("w") as plant_log, (out / "controller.log").open("w") as ctrl_log:
        try:
            processes.append(subprocess.Popen(plant, cwd=launch.NATIVE, env=env, stdout=plant_log,
                                              stderr=subprocess.STDOUT))
            time.sleep(.5)
            processes.append(subprocess.Popen(launch.command(conf, sim=True, domain=args.domain),
                                              cwd=launch.NATIVE, env=env, stdout=ctrl_log, stderr=subprocess.STDOUT))
            deadline = time.monotonic() + duration + 40.
            returned = None
            while time.monotonic() < deadline:
                log = (out / "controller.log").read_text(errors="replace")
                if any("Safety stop:" in line and "Process shutdown requested" not in line for line in log.splitlines()):
                    reason = "safety_stop"
                    break
                if "Clip completed:" in log and "FSM: HolosomaLoco" in log.rsplit("Clip completed:", 1)[-1]:
                    returned = returned or time.monotonic()
                    if time.monotonic() - returned >= 3.:  # stays up under Holosoma
                        reason = "completed_and_returned"
                        break
                if any(proc.poll() is not None for proc in processes):
                    reason = "process_exit"
                    break
                time.sleep(.05)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
    log = (out / "controller.log").read_text(errors="replace")
    faults = [line for line in log.splitlines() if "Safety stop:" in line and "Process shutdown requested" not in line]
    result = dict(clip=args.clip, result=reason, faults=faults, logs=str(out))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if reason == "completed_and_returned" else 1


def playlist_config(out, names, initial):
    if not names or len(set(names)) != len(names) or initial not in names:
        raise ValueError("The playlist needs unique clip names and must include the initial clip")
    available = {entry["name"]: entry for entry in launch.list_clips()}
    for name in names:
        if name not in available:
            raise ValueError(f"Unknown playlist clip: {name}")
    entries = [available[name] for name in names]
    motions = launch.motion_library(out, entries, initial)
    poses = {}
    for entry in entries:
        with np.load(motions / entry["file"], allow_pickle=False) as ref:
            pose = ref["joint_pos"][0]
        if pose.shape != (29,) or not np.all(np.isfinite(pose)):
            raise ValueError(f"Invalid first-frame joint positions: {entry['name']}")
        poses[entry["name"]] = pose
    playlist = [{"name": name, "reference_pose": poses[name].tolist()} for name in names]
    return launch.config(out, motions, q=poses[initial], standing_playlist=playlist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("list")
    preflight = modes.add_parser("preflight")
    preflight.add_argument("--clip")
    preflight.set_defaults(network="lo")
    real = modes.add_parser("real")
    real.add_argument("--clip", required=True)
    real.add_argument("--network", required=True)
    sim = modes.add_parser("sim")
    sim.add_argument("--clip", required=True)
    sim.add_argument("--domain", type=int, default=181)
    sim.add_argument("--scene", type=Path, default=STANDING_SCENE)
    sim.add_argument("--gui", action="store_true", help="show the MuJoCo viewer")
    modes.add_parser("qualify", help="Rebind the bundle to the local controller after C++ parity")
    for mode in (preflight, real):
        mode.add_argument("--playlist", nargs="+", metavar="CLIP",
                          help="Ordered standing-playback list, with --clip as the initial selection")
        mode.add_argument("--legacy-entry", action="store_true",
                          help="Use the old first-frame preparation and settle gate instead of direct entry")
    args = parser.parse_args()
    if args.mode == "list":
        print("\n".join(clip["name"] for clip in launch.list_clips()))
        return 0
    if args.mode == "qualify":
        launch.qualify()
        return 0
    if args.mode == "sim":
        return simulate(args)
    if args.mode == "real" and args.network in ("", "lo"):
        parser.error("Specify the wired robot interface")
    if args.playlist and not args.clip:
        parser.error("--playlist requires an initial --clip")
    if not args.clip:
        return launch.run_hardware(args)  # whole-library preflight
    launch.verify_files()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            cfg = hardware_config(Path(tmp), args.clip, args.playlist)
        except ValueError as error:
            parser.error(str(error))
        if not args.legacy_entry:
            direct_entry(cfg)
        cmd = launch.command(cfg, network=args.network, preflight=args.mode == "preflight")
        return subprocess.run(cmd, cwd=launch.NATIVE, env=launch.runtime_environment()).returncode


if __name__ == "__main__":
    raise SystemExit(main())
