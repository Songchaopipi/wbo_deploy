"""Build a separate six-clip library with collision-clear shoulder roll offsets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "policy"
MODEL = ROOT.parent / "single_support/policies/swinglinks3_24000_all1800_selected10/robot/scene.xml"
CLIPS = (
    "dance_basic_cross_turn_360_R_001__A306",
    "dance_basic_cross_turn_full_R_001__A309",
    "dance_basic_cross_turn_full_R_002__A308",
    "dance_basic_cross_turn_360_R_002__A308",
    "hurry_idle_hurry_turn_360_003__A169",
    "hurry_idle_hurry_turn_360_003__A171",
)
CLEARANCE = 0.040
SUBSTEPS = 4


def file_record(path):
    return {"size": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def dump_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def motion_samples(q):
    alpha = np.arange(SUBSTEPS)[None, :, None] / SUBSTEPS
    between = q[:-1, None, :] * (1 - alpha) + q[1:, None, :] * alpha
    return np.vstack((between.reshape(-1, q.shape[1]), q[-1]))


class CollisionCheck:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.footprint = np.zeros(self.model.ngeom, dtype=int)
        for i, side in enumerate(("left", "right")):
            root = self.model.body(f"{side}_shoulder_pitch_link").id
            for geom_id, body in enumerate(self.model.geom_bodyid):
                while body and body != root:
                    body = self.model.body_parentid[body]
                if body and self.model.geom_contype[geom_id]:
                    self.footprint[geom_id] = 1 << i
                    # Positive margins expose near pairs to mj_collision without
                    # stepping the dynamics or changing physical geometry.
                    self.model.geom_margin[geom_id] = CLEARANCE + 0.010

    def scan(self, samples, joint_qpos):
        clearance = [CLEARANCE + 0.010] * 2
        leg_overlap = (0., 0., "", "")
        for i, q in enumerate(samples):
            self.data.qpos[joint_qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_collision(self.model, self.data)
            for c in self.data.contact:
                a, b = c.geom1, c.geom2
                if min(self.model.geom_bodyid[a], self.model.geom_bodyid[b]) == 0:
                    continue
                sides = self.footprint[a] | self.footprint[b]
                for idx in (0, 1):
                    if sides & (1 << idx):
                        clearance[idx] = min(clearance[idx], float(c.dist))
                if sides == 0 and c.dist < -leg_overlap[0]:
                    leg_overlap = (-float(c.dist), i / SUBSTEPS,
                                   self.model.geom(a).name, self.model.geom(b).name)
        return np.array(clearance), leg_overlap


def retarget(source, destination, checker):
    model = checker.model
    with np.load(source, allow_pickle=False) as motion:
        arrays = {name: motion[name].copy() for name in motion.files}
    names = [x.decode() for x in arrays["joint_names"]]
    bodies = [x.decode() for x in arrays["body_names"]]
    jids = np.array([model.joint(n).id for n in names])
    adr, dofs = model.jnt_qposadr[jids], model.jnt_dofadr[jids]
    roll = [names.index(f"{side}_shoulder_roll_joint") for side in ("left", "right")]
    q = arrays["joint_pos"]
    samples = motion_samples(q.astype(float))
    before, other = checker.scan(samples, adr)
    shifts = np.zeros(2)
    for _ in range(76):
        adjusted = samples.copy()
        adjusted[:, roll] += shifts
        distance, _ = checker.scan(adjusted, adr)
        if np.all(distance >= CLEARANCE):
            break
        # Use constant offsets on a 0.01 rad grid to preserve arm joint
        # velocities and accelerations as well as timing of the source motion.
        shifts += (distance < CLEARANCE) * np.array([0.01, -0.01])
    else:
        raise ValueError(f"{source.stem}: could not find a small collision-clear offset")
    q[:, roll] += shifts.astype(q.dtype)
    if np.any(q < model.jnt_range[jids, 0] - 1e-6) or np.any(q > model.jnt_range[jids, 1] + 1e-6):
        raise ValueError(f"{source.stem}: retarget exceeds a physical joint limit")
    distance, residual = checker.scan(motion_samples(q.astype(float)), adr)
    if min(distance) < CLEARANCE or abs(residual[0] - other[0]) > 1e-8:
        raise ValueError(f"{source.stem}: final sampled geometry verification failed")

    data = mujoco.MjData(model)
    pelvis = bodies.index("pelvis")
    arm_bodies = [i for i, n in enumerate(bodies)
                  if any(k in n for k in ("shoulder", "elbow", "wrist"))]
    jp = np.empty((3, model.nv))
    jr = np.empty_like(jp)
    for frame, angles in enumerate(q):
        data.qpos[:3] = arrays["body_pos_w"][frame, pelvis]
        data.qpos[3:7] = arrays["body_quat_w"][frame, pelvis]
        data.qpos[adr] = angles
        data.qvel[:3] = arrays["body_lin_vel_w"][frame, pelvis]
        inverse = data.qpos[3:7].copy()
        inverse[1:] *= -1
        mujoco.mju_rotVecQuat(data.qvel[3:6], arrays["body_ang_vel_w"][frame, pelvis], inverse)
        data.qvel[dofs] = arrays["joint_vel"][frame]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        for idx in arm_bodies:
            body = model.body(bodies[idx]).id
            mujoco.mj_jacBody(model, data, jp, jr, body)
            arrays["body_pos_w"][frame, idx] = data.xpos[body]
            quat = data.xquat[body].copy()
            if np.dot(quat, arrays["body_quat_w"][frame, idx]) < 0:
                quat *= -1
            arrays["body_quat_w"][frame, idx] = quat
            arrays["body_lin_vel_w"][frame, idx] = jp @ data.qvel
            arrays["body_ang_vel_w"][frame, idx] = jr @ data.qvel
    np.savez(destination, **arrays)
    return {
        "source_sha256": file_record(source)["sha256"],
        "derived_sha256": file_record(destination)["sha256"],
        "frames": len(q),
        "fps": float(arrays["fps"].item()),
        "shoulder_roll_offsets_rad_left_right": shifts.round(2).tolist(),
        "source_min_arm_clearance_m_left_right": before.tolist(),
        "derived_min_arm_clearance_m_left_right": distance.tolist(),
        "unmodified_non_arm_max_overlap_m": residual[0],
        "unmodified_non_arm_overlap_frame": residual[1] if residual[0] else None,
        "unmodified_non_arm_overlap_geoms": list(residual[2:]) if residual[0] else [],
    }


def build(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        working = Path(staging) / "pack"
        policy = working / "policy"
        motions = policy / "motions"
        motions.mkdir(parents=True)
        manifest = json.loads((SOURCE / "bundle_manifest.json").read_text())
        original = json.loads((SOURCE / "motions/motion_manifest.json").read_text())
        by_name = {c["name"]: c for c in original["clips"]}
        for rel, expected in manifest["files"].items():
            source = SOURCE / rel
            if file_record(source) != expected:
                raise ValueError(f"Source digest mismatch for {rel}")
            if not rel.startswith("motions/"):
                (policy / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, policy / rel)
        # The parity entry is a fixture dependency, excluded from the playable list.
        export = json.loads((policy / "params/export_report.json").read_text())
        replay = export["replay"]["case"] + ".npz"
        shutil.copyfile(SOURCE / "motions" / replay, motions / replay)
        export["offline_preflight"] = "Derived motion library pending independent offline preflight"
        dump_json(policy / "params/export_report.json", export)

        checker = CollisionCheck()
        results = {}
        clips = []
        for name in CLIPS:
            filename = by_name[name]["file"]
            result = retarget(SOURCE / "motions" / filename, motions / filename, checker)
            results[name] = result
            clips.append({"name": name, "file": filename, "frames": result["frames"],
                          "fps": result["fps"], "sha256": result["derived_sha256"],
                          "source_sha256": result["source_sha256"]})
        index = {"default": CLIPS[0], "clips": [{"name": c["name"], "file": c["file"]} for c in clips]}
        (motions / "manifest.yaml").write_text(yaml.safe_dump(index, sort_keys=False))
        original.update(default=index["default"], clips=clips, motion_values_changed=True,
                        files={p.name: file_record(p) for p in sorted(motions.iterdir())})
        dump_json(motions / "motion_manifest.json", original)
        manifest.update(hardware_validated=False, files={str(p.relative_to(policy)): file_record(p)
                        for p in sorted(policy.rglob("*")) if p.is_file()})
        dump_json(policy / "bundle_manifest.json", manifest)
        dump_json(working / "geometry.json", dict(
            model=str(MODEL.relative_to(ROOT.parent)), model_sha256=file_record(MODEL)["sha256"],
            clearance_target_m=CLEARANCE, interpolated_samples_per_interval=SUBSTEPS,
            original_bundle_manifest_sha256=file_record(SOURCE / "bundle_manifest.json")["sha256"],
            clips=results))
        working.rename(output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "rotation_arms")
    build(parser.parse_args().output)
