"""Replay the trained N1a leg policy with its original scripted upper-body targets."""
import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "policy")
    parser.add_argument("--family", choices=("F0", "F1", "F2", "F3", "F4"), default="F1")
    parser.add_argument("--vx", type=float, default=0.)
    parser.add_argument("--duration", type=float, default=20.)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    sys.path.insert(0, str(bundle))
    from deploy import PolicyRuntime
    from native import Condition, simulate, rotation_with_yaw

    runtime = PolicyRuntime(bundle)
    if runtime.kind != "N1a":
        raise ValueError("Expected a scripted-upper-body N1a policy")
    with np.load(bundle / "initial.npz") as data:
        initial = {key: data[key] for key in data.files}
    with np.load(bundle / "routines.npz") as data:
        script = data[args.family]
    if not 0 <= args.sample < script.shape[1] or not 0 < args.duration <= (len(script)-1)*runtime.dt:
        parser.error("Sample or duration exceeds exported routine")
    if args.headless:
        case = Condition(f"{args.family}_vx{args.vx:g}", args.vx, args.duration, 1, family=int(args.family[-1]))
        result = simulate(runtime, case, args.sample, initial, script)
        print(json.dumps(result, indent=2))
        return int(result["fell"])
    from mujoco import viewer
    model = runtime.model
    state = mujoco.MjData(model)
    state.qpos[:] = initial["qpos"]
    state.qvel[:] = initial["qvel"]
    base_quat = state.qpos[runtime.root_qadr+3:runtime.root_qadr+7]
    base_quat[:] = rotation_with_yaw(base_quat.copy(), 0.)
    mujoco.mj_forward(model, state)
    runtime.reset()
    with viewer.launch_passive(model, state) as view:
        view.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        view.cam.trackbodyid = runtime.pelvis
        view.cam.distance = 3.1
        for step in range(round(args.duration/runtime.dt)):
            if not view.is_running():
                break
            start = time.monotonic()
            target = script[step, args.sample, 0]
            preview = script[step, args.sample, 1:].reshape(-1)
            command = runtime.control(runtime.packet_from_sim(state), (args.vx,0.,0.), (.8,.75), target, preview)
            state.ctrl[runtime.actuators] = command.target_rad
            mujoco.mj_step(model, state, nstep=int(runtime.meta["decimation"]))
            mujoco.mj_fwdPosition(model, state)
            view.sync()
            time.sleep(max(0.,runtime.dt-(time.monotonic()-start)))
        while view.is_running():
            view.sync()
            time.sleep(.04)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
