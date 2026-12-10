"""Prepare portable stationary reference-pose initializations for loopback MuJoCo."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "scenes/base.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path, default=ROOT / "policy/motions")
    parser.add_argument("--scenes", type=Path, default=ROOT / "scenes")
    args = parser.parse_args()
    for path in sorted(args.motions.glob("*.npz")):
        spec = mujoco.MjSpec.from_file(str(args.scenes / "base.xml"))
        original = spec.compile()
        spec.option.timestep = .001
        with np.load(path, allow_pickle=False) as ref:
            names = [name.decode() for name in ref["joint_names"]]
            pelvis = list(ref["body_names"]).index(b"pelvis")
            q = ref["joint_pos"][0].astype(float)
            p = ref["body_pos_w"][0, pelvis].astype(float)
            quat = ref["body_quat_w"][0, pelvis].astype(float)
        # Preserve the physical joint transforms at every encoder position,
        # changing only the default pose compiled into the simulation model.
        p[:2] = 0.0
        quat /= np.linalg.norm(quat)
        for name, value in zip(names, q):
            joint = spec.joint(name)
            body = joint.parent
            angle = value - joint.ref
            axis = np.asarray(joint.axis)
            rotation = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
            old_quat = np.asarray(body.quat).copy()
            matrix = np.zeros(9)
            relative = np.zeros(9)
            mujoco.mju_quat2Mat(matrix, old_quat)
            mujoco.mju_quat2Mat(relative, rotation)
            anchor = np.asarray(joint.pos)
            body.pos = np.asarray(body.pos) + matrix.reshape(3, 3) @ (anchor - relative.reshape(3, 3) @ anchor)
            combined = np.zeros(4)
            mujoco.mju_mulQuat(combined, old_quat, rotation)
            body.quat = combined
            joint.ref = value
        root = spec.body("pelvis")
        root.pos, root.quat = p, quat
        output = args.scenes / (path.stem + ".xml")
        output.write_text(spec.to_xml())
        compiled = mujoco.MjModel.from_xml_path(str(output))
        initial = np.r_[p, quat, q]
        old_state, new_state = mujoco.MjData(original), mujoco.MjData(compiled)
        np.testing.assert_allclose(compiled.qpos0, initial, atol=5e-6)
        for perturb in (0., .035):
            state = initial.copy()
            state[7:] += perturb * np.sin(np.arange(29))
            old_state.qpos[:] = new_state.qpos[:] = state
            mujoco.mj_kinematics(original, old_state)
            mujoco.mj_kinematics(compiled, new_state)
            np.testing.assert_allclose(old_state.xpos, new_state.xpos, atol=6e-6)
            np.testing.assert_allclose(old_state.xmat, new_state.xmat, atol=1.2e-5)
        print(path.stem, "FK preserved")


if __name__ == "__main__":
    main()
