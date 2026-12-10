"""List, preflight or run motions from the frozen NWBO release."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

RELEASE = Path(__file__).resolve().parent
os.environ["NWBO_TRACKING_BUNDLE"] = str(RELEASE / "policy")
sys.path.insert(0, str(RELEASE.parent))
import launch

launch.CONTROLLER = launch.NATIVE / "build/wbc_g1_ctrl_measured_entry"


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
    for mode in (preflight, real):
        mode.add_argument("--playlist", nargs="+", metavar="CLIP",
                          help="Ordered standing-playback list, with --clip as the initial selection")
    args = parser.parse_args()
    if args.mode == "list":
        print("\n".join(clip["name"] for clip in launch.list_clips()))
        return 0
    if args.mode == "real" and args.network in ("", "lo"):
        parser.error("Specify the wired robot interface")
    if args.playlist:
        if not args.clip:
            parser.error("--playlist requires an initial --clip")
        launch.verify_files()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                cfg = playlist_config(Path(tmp), args.playlist, args.clip)
            except ValueError as error:
                parser.error(str(error))
            cmd = launch.command(cfg, network=args.network, preflight=args.mode == "preflight")
            return subprocess.run(cmd, cwd=launch.NATIVE, env=launch.runtime_environment()).returncode
    return launch.run_hardware(args)


if __name__ == "__main__":
    raise SystemExit(main())
