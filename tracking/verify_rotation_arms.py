"""Independently check the six derived files against native geometry and source motion."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import mujoco
import numpy as np

from prepare_rotation_arms import CLIPS, MODEL, ROOT, SOURCE, file_record


def physical_pairs(model):
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] and model.geom_contype[i]]
    excludes = set(model.exclude_signature)
    pairs = []
    for a, b in combinations(geoms, 2):
        ba, bb = sorted((model.geom_bodyid[a], model.geom_bodyid[b]))
        if ba == bb or (ba << 16) + bb in excludes:
            continue
        if model.body_parentid[bb] == ba:
            continue
        if not ((model.geom_contype[a] & model.geom_conaffinity[b])
                or (model.geom_contype[b] & model.geom_conaffinity[a])):
            continue
        names = (model.body(ba).name, model.body(bb).name)
        arm = any(k in n for n in names for k in ("shoulder", "elbow", "wrist"))
        pairs.append((a, b, arm))
    return pairs


def verify_clip(name, original, derived, model, pairs, geom_record):
    if file_record(original)["sha256"] != geom_record["source_sha256"]:
        raise ValueError(f"{name}: source hash changed")
    if file_record(derived)["sha256"] != geom_record["derived_sha256"]:
        raise ValueError(f"{name}: derived hash changed")
    with np.load(original) as old, np.load(derived) as new:
        q = new["joint_pos"]
        dq = new["joint_vel"]
        names = [k.decode() for k in new["joint_names"]]
        bodies = [k.decode() for k in new["body_names"]]
        arm = [any(k in x for k in ("shoulder", "elbow", "wrist")) for x in bodies]
        fixed = [i for i, n in enumerate(names) if "shoulder_roll" not in n]
        for key in ("joint_names", "body_names", "fps", "joint_vel"):
            np.testing.assert_array_equal(new[key], old[key])
        np.testing.assert_array_equal(q[:, fixed], old["joint_pos"][:, fixed])
        shifts = q - old["joint_pos"]
        np.testing.assert_allclose(shifts, np.broadcast_to(shifts[:1], shifts.shape), atol=2e-7)
        world = {k: new[k] for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")}
        for key, val in world.items():
            np.testing.assert_array_equal(val[:, np.logical_not(arm)], old[key][:, np.logical_not(arm)])
        fps = new["fps"].item()
        np.testing.assert_allclose(np.gradient(q, 1/fps, axis=0), dq, atol=2e-5)
    ids = [model.joint(n).id for n in names]
    adrs = model.jnt_qposadr[ids]
    dofs = model.jnt_dofadr[ids]
    np.testing.assert_array_less(q.max(axis=0), model.jnt_range[ids, 1] + 1e-6)
    np.testing.assert_array_less(model.jnt_range[ids, 0] - 1e-6, q.min(axis=0))
    bids = [model.body(n).id for n in bodies]
    data = mujoco.MjData(model)
    near = np.empty(6)
    min_arm, min_leg = .1, .1
    worst_other = []
    for t in range(4 * (len(q)-1) + 1):
        i, step = divmod(t, 4)
        data.qpos[adrs] = q[i] if step == 0 else (1 - step/4)*q[i] + step/4*q[i+1]
        if step == 0:
            data.qpos[:3] = world["body_pos_w"][i, 0]
            data.qpos[3:7] = world["body_quat_w"][i, 0]
            data.qvel[:3] = world["body_lin_vel_w"][i, 0]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, data.qpos[3:7])
            data.qvel[3:6] = rotation.reshape(3, 3).T @ world["body_ang_vel_w"][i, 0]
            data.qvel[dofs] = dq[i]
        mujoco.mj_forward(model, data)
        if step == 0:
            np.testing.assert_allclose(data.xpos[bids], world["body_pos_w"][i], atol=7e-6)
            dot = np.einsum("ij,ij->i", data.xquat[bids], world["body_quat_w"][i])
            np.testing.assert_allclose(abs(dot), 1, atol=2e-6)
            # mj_objectVelocity provides body-COM velocity. Shift to the
            # link origin used by the motion file.
            spatial = np.empty(6)
            for idx, body in enumerate(bids):
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, spatial, 0)
                linear = spatial[3:] + np.cross(spatial[:3], data.xpos[body] - data.xipos[body])
                np.testing.assert_allclose(spatial[:3], world["body_ang_vel_w"][i, idx], atol=3e-5)
                np.testing.assert_allclose(linear, world["body_lin_vel_w"][i, idx], atol=3e-5)
        for a, b, arm_pair in pairs:
            dist = mujoco.mj_geomDistance(model, data, a, b, .1, near)
            if arm_pair:
                min_arm = min(dist, min_arm)
            elif dist < min_leg:
                min_leg = dist
                worst_other = [model.geom(a).name, model.geom(b).name, t/4]
    if abs(min(0., min_leg) + geom_record["unmodified_non_arm_max_overlap_m"]) > 2e-6:
        raise ValueError(f"{name}: geometry inconsistent: {min_arm=}, {min_leg=}, {worst_other=}")
    return dict(frames=len(q), fps=fps, physical_geom_pairs=len(pairs),
                minimum_arm_clearance_m=min_arm, minimum_non_arm_clearance_m=min_leg,
                nearest_non_arm_pair_frame=worst_other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=ROOT / "rotation_arms")
    args = parser.parse_args()
    geometry = json.loads((args.package / "geometry.json").read_text())
    if geometry["model_sha256"] != file_record(MODEL)["sha256"]:
        raise ValueError("Physics model hash mismatch")
    if geometry["original_bundle_manifest_sha256"] != file_record(SOURCE / "bundle_manifest.json")["sha256"]:
        raise ValueError("Original policy manifest hash mismatch")
    for root in (SOURCE, args.package / "policy"):
        manifest = json.loads((root / "bundle_manifest.json").read_text())
        for rel, expected in manifest["files"].items():
            if file_record(root / rel) != expected:
                raise ValueError(f"Bundle integrity mismatch: {root / rel}")
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    pairs = physical_pairs(model)
    for name in CLIPS:
        result = verify_clip(name, SOURCE / "motions" / (name + ".npz"),
                             args.package / "policy/motions" / (name + ".npz"),
                             model, pairs, geometry["clips"][name])
        print(json.dumps(dict(clip=name, **result)), flush=True)


if __name__ == "__main__":
    main()
