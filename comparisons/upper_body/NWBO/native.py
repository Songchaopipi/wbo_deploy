"""Run the deployment adapter in native CPU MuJoCo without mjlab or Torch."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from deploy import PolicyRuntime, SensorPacket, angle, imu_rotation, yaw


@dataclass(frozen=True)
class Condition:
    name: str
    speed: float
    duration: float
    reps: int
    family: int | None = None
    course: bool = False
    side_push_n: float = 0.


def conditions(task):
    if task == "N0":
        return [
            Condition("walk_0.5", .5, 30., 32, course=True),
            Condition("walk_0.8", .8, 30., 32, course=True),
            Condition("stand", 0., 60., 1),
            Condition("left_push", .5, 10., 4, side_push_n=50.),
            Condition("right_push", .5, 10., 4, side_push_n=-50.),
        ]
    return [
        Condition(f"family_{family}_speed_{speed:g}", speed, 20., 4, family=family)
        for family in range(5) for speed in (0., .5)
    ]


def check_parity(runtime, bundle):
    with np.load(bundle / "reference.npz") as frames:
        n = len(frames["reference"])
        if n < 200:
            raise ValueError("At least 200 original environment frames are required")
        obs_error, action_error, target_error, reference_error = 0., 0., 0., 0.
        states = {}
        for i in range(n):
            packet = SensorPacket(frames["quat"][i], frames["gyro"][i], frames["q"][i], frames["dq"][i])
            target = frames["upper_target"][i] if runtime.kind != "N0" else None
            preview = frames["upper_preview"][i] if runtime.kind != "N0" else None
            obs, _ = runtime.observe(
                packet, frames["twist"][i], frames["gait"][i], frames["last_action"][i],
                frames["reference"][i], frames["episode_step"][i], target, preview,
            )
            act = runtime.infer(obs)
            clipped = np.clip(act, -runtime.clip, runtime.clip) if runtime.clip is not None else act
            pred_target = runtime.targets(clipped, target)
            obs_error = max(obs_error, float(np.max(np.abs(obs - frames["obs"][i]))))
            action_error = max(action_error, float(np.max(np.abs(act - frames["action"][i]))))
            target_error = max(target_error, float(np.max(np.abs(pred_target - frames["joint_target"][i]))))

            slot = i % runtime.meta["reference_envs"]
            step = int(frames["episode_step"][i])
            previous_step, ref = states.get(slot, (-1, None))
            runtime.step_index = step
            runtime.reference = ref if step == previous_step + 1 else None
            predicted = runtime.integrate_reference(packet, frames["twist"][i, 2])
            reference_error = max(reference_error, abs(angle(predicted - frames["reference"][i])))
            states[slot] = step, predicted
    return {
        "frames": n, "max_observation_error": obs_error, "max_action_error": action_error,
        "max_target_error_rad": target_error, "max_reference_error_rad": reference_error,
        "passed": max(obs_error, action_error, target_error, reference_error) < 1e-4,
    }


def rotation_with_yaw(quaternion, heading):
    """Reorient the initial attitude relative to the straight marked course."""
    current = yaw(imu_rotation(quaternion))
    half = .5 * (heading - current)
    spin = np.array([math.cos(half), 0., 0., math.sin(half)])
    aligned = np.empty(4)
    mujoco.mju_mulQuat(aligned, spin, quaternion)
    return aligned


def simulate(runtime, case, rep, initial, script):
    m = runtime.model
    d = mujoco.MjData(m)
    runtime.reset()
    d.qpos[:] = initial["qpos"]
    d.qvel[:] = initial["qvel"]
    qadr = runtime.root_qadr
    rng = np.random.default_rng(rep)
    # Align the randomized fixture with the marked +x course, retaining its
    # base tilt. Each repetition adds the same small perturbations across cases.
    heading = float(rng.uniform(-.035, .035)) if case.reps > 1 else 0.
    base_rotation = d.qpos[qadr + 3:qadr + 7]
    base_rotation[:] = rotation_with_yaw(base_rotation.copy(), heading)
    if case.reps > 1:
        d.qvel[runtime.vadr] += rng.uniform(-.02, .02)
    mujoco.mj_forward(m, d)
    twist = [case.speed, 0., 0.]
    gait = [.8, .75]
    dec = int(runtime.meta["decimation"])
    foot_ids = [m.site(f"robot/{name}_foot").id for name in ("left", "right")]
    start = d.subtree_com[runtime.pelvis, :2].copy()
    initial_feet = d.site_xpos[foot_ids, :2].copy()
    initial_foot_yaw = [yaw(matrix.reshape(3, 3)) for matrix in d.site_xmat[foot_ids]]
    fell, reached, steps = False, False, 0
    p0 = d.xpos[runtime.pelvis, 2]
    origin_z = float(initial["ground_z"])
    if p0 - origin_z < .5:
        raise ValueError("The native scene initializes below the fall threshold")
    ground = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
    permissible = set()
    for i in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "foot" in name:
            permissible.add(i)
    heading_error, upper_error = [], []
    previous = np.zeros(2)
    sample_time = None
    for step in range(round(case.duration / runtime.dt)):
        target = script[step, rep, 0] if script is not None else None
        preview = script[step, rep, 1:].reshape(-1) if script is not None else None
        command = runtime.control(runtime.packet_from_sim(d), twist, gait, target, preview)
        heading_error.append(abs(angle(command.whole_body_heading - runtime.reference)))
        if target is not None:
            upper_error.append(float(np.mean(np.square(d.qpos[runtime.qadr[runtime.upper_ids]] - target))))
        d.ctrl[runtime.actuators] = command.target_rad
        d.xfrc_applied[runtime.pelvis, 1] = case.side_push_n if 4. <= step * runtime.dt < 4.1 else 0.
        mujoco.mj_step(m, d, nstep=dec)
        mujoco.mj_fwdPosition(m, d)
        steps += 1
        illegal_contact = any(
            (c.geom1 in ground and c.geom2 not in ground and c.geom2 not in permissible
             or c.geom2 in ground and c.geom1 not in ground and c.geom1 not in permissible)
            and c.dist <= 0
            for c in d.contact
        )
        fell = bool(d.xpos[runtime.pelvis, 2] - origin_z < .5 or illegal_contact or not np.isfinite(d.qpos).all())
        if fell:
            break
        displacement = d.subtree_com[runtime.pelvis, :2] - start
        if case.course and displacement[0] >= 10.:
            blend = (10. - previous[0]) / (displacement[0] - previous[0])
            displacement = previous + blend * (displacement - previous)
            sample_time = (step + blend) * runtime.dt
            reached = True
            break
        previous = displacement
    if not reached:
        displacement = d.subtree_com[runtime.pelvis, :2] - start
        sample_time = steps * runtime.dt
    foot_delta = d.site_xpos[foot_ids, :2] - initial_feet
    foot_yaw = [angle(yaw(matrix.reshape(3, 3)) - first)
                for matrix, first in zip(d.site_xmat[foot_ids], initial_foot_yaw, strict=True)]
    return {
        "condition": case.name, "trial": rep, "speed_cmd_mps": case.speed, "duration_s": sample_time,
        "fell": int(fell), "finish": int(reached if case.course else not fell),
        "timeout": int(case.course and not (reached or fell)),
        "forward_m": float(displacement[0]), "lateral_offset_m": abs(float(displacement[1])),
        "achieved_forward_mps": float(displacement[0]) / sample_time,
        "nwbo_heading_mae_deg": math.degrees(float(np.mean(heading_error))),
        "foot_planar_drift_m": float(np.linalg.norm(foot_delta, axis=1).mean()),
        "foot_heading_drift_deg": math.degrees(float(np.abs(foot_yaw).mean())),
        "upper_rmse_rad": math.sqrt(float(np.mean(upper_error))) if upper_error else None,
    }


def run(bundle, output, *, parity_only=False):
    runtime = PolicyRuntime(bundle)
    parity = check_parity(runtime, bundle)
    result = {"parity": parity, "conditions": [], "go": False}
    if parity["passed"] and not parity_only:
        with np.load(bundle / "initial.npz") as data:
            initial = {key: data[key] for key in data.files}
        if runtime.kind != "N0":
            with np.load(bundle / "routines.npz") as data:
                routines = {key: data[key] for key in data.files}
        trials = []
        for case in conditions(runtime.kind):
            script = None if case.family is None else routines[f"F{case.family}"]
            for rep in range(case.reps):
                trials.append(simulate(runtime, case, rep, initial, script))
            print(f"Native MuJoCo: {case.name} ({case.reps} trials)", flush=True)
        with (output / "sim2sim_trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)
        grouped = defaultdict(list)
        for result_row in trials:
            grouped[result_row["condition"]].append(result_row)
        rows = [
            {
                "name": key, "trials": len(items), "falls": sum(i["fell"] for i in items),
                "finished": sum(i["finish"] for i in items), "timeouts": sum(i["timeout"] for i in items),
                "mean_lateral_offset_m": float(np.mean([i["lateral_offset_m"] for i in items])),
                "mean_achieved_speed_mps": float(np.mean([i["achieved_forward_mps"] for i in items])),
            }
            for key, items in grouped.items()
        ]
        result["conditions"] = rows
        result["go"] = all(row["falls"] / row["trials"] <= .05 for row in rows)
    report_name = "parity.json" if parity_only else "sim2sim.json"
    (output / report_name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return parity["passed"] if parity_only else result["go"]


def play(bundle: Path, speed: float, stand_seconds: float) -> None:
    from mujoco import viewer

    runtime = PolicyRuntime(bundle)
    if runtime.kind != "N0":
        raise ValueError("Velocity-command playback requires an H1 walking bundle")
    model = runtime.model
    data = mujoco.MjData(model)
    with np.load(bundle / "initial.npz") as initial:
        data.qpos[:] = initial["qpos"]
        data.qvel[:] = initial["qvel"]
    mujoco.mj_forward(model, data)
    runtime.reset()
    decimation = int(runtime.meta["decimation"])
    with viewer.launch_passive(model, data) as window:
        window.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        window.cam.trackbodyid = runtime.pelvis
        window.cam.distance = 3.0
        while window.is_running():
            start = time.monotonic()
            vx = 0.0 if data.time < stand_seconds else speed
            command = runtime.control(runtime.packet_from_sim(data), (vx, 0., 0.), (.8, .75))
            data.ctrl[runtime.actuators] = command.target_rad
            mujoco.mj_step(model, data, nstep=decimation)
            mujoco.mj_fwdPosition(model, data)
            window.sync()
            time.sleep(max(0., runtime.dt - (time.monotonic() - start)))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("bundle", type=Path)
    args.add_argument("output", nargs="?", type=Path)
    args.add_argument("--parity-only", action="store_true")
    args.add_argument("--viewer", action="store_true", help="Open the native walking viewer")
    args.add_argument("--speed", type=float, default=.6, help="Viewer forward speed in m/s")
    args.add_argument("--stand-seconds", type=float, default=4., help="Initial standing time in the viewer")
    p = args.parse_args()
    if p.viewer:
        if p.output is not None or p.parity_only:
            args.error("Use --viewer by itself, with optional speed and standing time")
        if not math.isfinite(p.speed) or not math.isfinite(p.stand_seconds) or p.stand_seconds < 0:
            args.error("Speed must be finite and standing time must be finite and nonnegative")
        play(p.bundle, p.speed, p.stand_seconds)
        sys.exit(0)
    if p.output is None:
        args.error("A report output directory is required for batch or parity evaluation")
    p.output.mkdir(parents=True, exist_ok=True)
    sys.exit(0 if run(p.bundle, p.output, parity_only=p.parity_only) else 1)
