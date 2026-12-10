"""Make a sim2sim bundle whose motion library is a list of training-corpus clips.

usage: corpus_to_bundle.py SOURCE_BUNDLE CLIPS_CSV OUT_BUNDLE
CLIPS_CSV has columns id, category, clip (corpus name), take. Clip names in the
bundle are "<id>_<category>__<take>". Body poses come from MuJoCo forward
kinematics of tracking/scenes/base.xml; body velocities are central differences
(pelvis velocities are the corpus root velocities). Run qualify afterwards.
"""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml

CORPUS = Path("/home/songchao/NWBO_archive/tracking_data/wbc_mjlab/data/g1_supermimic_20261114/train_all")
SCENE = Path(__file__).resolve().parents[1] / "scenes/base.xml"
FPS = 50.0


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def fk_clip(model, data, body_ids, qadr, root_pos, root_quat, joint_pos):
    T = len(root_pos)
    pos = np.zeros((T, len(body_ids), 3)); quat = np.zeros((T, len(body_ids), 4))
    for t in range(T):
        data.qpos[:3] = root_pos[t]; data.qpos[3:7] = root_quat[t]; data.qpos[qadr] = joint_pos[t]
        mujoco.mj_kinematics(model, data)
        pos[t] = data.xpos[body_ids]; quat[t] = data.xquat[body_ids]
    for t in range(1, T):  # sign continuity
        flip = (quat[t] * quat[t - 1]).sum(-1) < 0
        quat[t, flip] *= -1
    lin = np.gradient(pos, 1 / FPS, axis=0)
    dq = np.gradient(quat, 1 / FPS, axis=0)
    conj = quat * np.array([1, -1, -1, -1])
    ang = 2 * quat_mul(dq, conj)[..., 1:]
    return pos, quat, lin, ang


def main():
    src, table, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = list(csv.DictReader(open(table)))
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, ignore=lambda d, files: [f for f in files if Path(d).name == "motions" and f.endswith(".npz")])
    motions = out / "motions"
    template = json.loads((src / "motions/motion_manifest.json").read_text())
    body_names = template["body_names"]; joint_names = template["joint_names"]
    corpus_joints = json.loads((CORPUS / "joint_names.json").read_text())
    if corpus_joints != joint_names:
        raise ValueError("corpus joint order differs from the bundle")
    model = mujoco.MjModel.from_xml_path(str(SCENE)); data = mujoco.MjData(model)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names]
    if min(body_ids) < 0:
        raise ValueError("body missing from the scene")
    qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joint_names]
    names = json.loads((CORPUS / "motion_names.json").read_text()); index = {n: i for i, n in enumerate(names)}
    ends = np.load(CORPUS / "motion_ends.npy"); starts = np.concatenate(([0], ends[:-1]))
    mm = {k: np.load(CORPUS / f"{k}.npy", mmap_mode="r") for k in
          ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")}
    clips = []
    for r in rows:
        i = index[r["clip"]]; a, b = int(starts[i]), int(ends[i])
        f = {k: np.asarray(v[a:b], dtype=np.float64) for k, v in mm.items()}
        f["root_quat_w"] /= np.linalg.norm(f["root_quat_w"], axis=-1, keepdims=True)
        pos, quat, lin, ang = fk_clip(model, data, body_ids, qadr, f["root_pos_w"], f["root_quat_w"], f["joint_pos"])
        lin[:, 0] = f["root_lin_vel_w"]; ang[:, 0] = f["root_ang_vel_w"]
        name = f"{r['id']}_{r['category']}__{r['take']}"
        path = motions / f"{name}.npz"
        np.savez(path, joint_pos=f["joint_pos"].astype(np.float32), joint_vel=f["joint_vel"].astype(np.float32),
                 body_pos_w=pos.astype(np.float32), body_quat_w=quat.astype(np.float32),
                 body_lin_vel_w=lin.astype(np.float32), body_ang_vel_w=ang.astype(np.float32),
                 fps=np.array([FPS]), joint_names=np.array([j.encode() for j in joint_names]),
                 body_names=np.array([n.encode() for n in body_names]))
        sha = digest(path)
        clips.append(dict(name=name, file=path.name, source=f"{CORPUS}#{r['clip']}", source_sha256=sha,
                          frames=b - a, fps=FPS, duration_seconds=round((b - a) / FPS, 3),
                          body_names_assumed_canonical=False, omitted_metadata=[], sha256=sha))
    # the C++ parity fixture replays its own reference; keep that file (not in the clip list)
    case = json.loads((src / "params/export_report.json").read_text())["replay"]["case"]
    shutil.copy2(src / "motions" / f"{case}.npz", motions / f"{case}.npz")
    (motions / "manifest.yaml").write_text(yaml.safe_dump(
        dict(default=clips[0]["name"], clips=[dict(name=c["name"], file=c["file"]) for c in clips]), sort_keys=False))
    manifest = dict(template, default=clips[0]["name"], clips=clips)
    manifest["files"] = {p.name: {"sha256": digest(p), "size": p.stat().st_size}
                         for p in sorted(motions.iterdir()) if p.is_file() and p.name != "motion_manifest.json"}
    (motions / "motion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    bundle = json.loads((out / "bundle_manifest.json").read_text())
    bundle["files"] = {str(p.relative_to(out)): {"sha256": digest(p), "size": p.stat().st_size}
                       for p in sorted(out.rglob("*")) if p.is_file() and p.name != "bundle_manifest.json"}
    (out / "bundle_manifest.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"{len(clips)} clips -> {out}")


if __name__ == "__main__":
    main()
