"""Offline FK checks on the actual SuperMimic12000 training scene."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import yaml

try:
    import mujoco
except ModuleNotFoundError:
    mujoco = None

from scripts.prepare_motion_library import BODY_NAMES, JOINT_NAMES


ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "config/policy/supermimic_wbo_recovery_12000/robot/scene.xml"
SCRIPT = ROOT / "scripts/supermimic_kinematics.py"
VELOCITIES = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


@unittest.skipUnless(mujoco is not None and SCENE.is_file(), "Needs MuJoCo and training scene")
class SuperMimicKinematicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("supermimic_kinematics", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.kinematics_type = module.Kinematics
        cls.nominal = np.asarray(yaml.safe_load((ROOT / "config/robot_defaults.yaml").read_text())
                                 ["default_joint_pos"], dtype=np.float64)
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.joints = [cls.model.joint(name).qposadr[0] for name in JOINT_NAMES]
        cls.bodies = [cls.model.body(name).id for name in BODY_NAMES]
        free = np.flatnonzero(cls.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        cls.root = int(cls.model.jnt_qposadr[free[0]])

    def setUp(self):
        guard = patch.object(mujoco, "mj_step", side_effect=AssertionError("No physics stepping"))
        guard.start()
        self.addCleanup(guard.stop)
        self.kinematics = self.kinematics_type(SCENE, list(JOINT_NAMES), list(BODY_NAMES))

    def reference(self, q, position, quaternion):
        data = mujoco.MjData(self.model)
        data.qpos[self.joints] = q
        data.qpos[self.root:self.root + 7] = np.r_[position, quaternion]
        mujoco.mj_forward(self.model, data)
        return data

    def motion(self):
        fps = 200.
        t = (np.arange(9) - 4) / fps
        q = self.nominal + .06 * np.sin(t[:, None] * np.linspace(1., 3., 29))
        position = np.column_stack((.1 + .2 * t, -.2 + .1 * t ** 2, .9 + .1 * t))
        roll, pitch, yaw = -.2 + .4 * t, .3 - .7 * t, .8 + 1.1 * t
        cr, cp, cy = np.cos(roll / 2), np.cos(pitch / 2), np.cos(yaw / 2)
        sr, sp, sy = np.sin(roll / 2), np.sin(pitch / 2), np.sin(yaw / 2)
        quaternion = np.column_stack((cr * cp * cy + sr * sp * sy,
                                      sr * cp * cy - cr * sp * sy,
                                      cr * sp * cy + sr * cp * sy,
                                      cr * cp * sy - sr * sp * cy))
        return q, position, quaternion, fps

    def test_nominal_and_changed_postures_put_collision_capsules_on_floor(self):
        xml = ET.parse(SCENE)
        crouched = self.nominal.copy()
        crouched[[0, 6]], crouched[[3, 9]], crouched[[4, 10]] = -.35, .7, -.35
        tilted = self.nominal.copy()
        tilted[[4, 10]] += .2
        heights = []
        for q in (self.nominal, crouched, tilted):
            with self.subTest(q=q.tolist()):
                before = q.copy()
                position = self.kinematics.nominal_root_position(q)
                np.testing.assert_array_equal(position[:2], [0., 0.])
                np.testing.assert_array_equal(q, before)
                heights.append(position[2])
                data = self.reference(q, position, [1., 0., 0., 0.])
                np.testing.assert_allclose(data.xquat[self.bodies[0]], [1, 0, 0, 0], atol=1e-12)
                for side in ("left", "right"):
                    name = side + "_ankle_roll_link"
                    body = self.model.body(name).id
                    rotation = data.xmat[body].reshape(3, 3)
                    bottoms = []
                    for geom in xml.findall(f".//body[@name='{name}']/geom[@class='foot_capsule']"):
                        endpoints = np.fromstring(geom.attrib["fromto"], sep=" ").reshape(2, 3)
                        world = endpoints @ rotation.T + data.xpos[body]
                        radius = self.model.geom(geom.attrib["name"]).size[0]
                        bottoms.append(world[:, 2].min() - radius)
                    self.assertEqual(len(bottoms), 7)
                    self.assertGreaterEqual(min(bottoms), -1e-10)
                    self.assertAlmostEqual(min(bottoms), 0., places=9)
        self.assertGreater(abs(heights[0] - heights[1]), .01)

    def test_stationary_nominal_frames_have_expected_shapes_and_zero_velocities(self):
        position = self.kinematics.nominal_root_position(self.nominal)
        for count in (1, 2, 5):
            with self.subTest(count=count):
                result = self.kinematics.frames(np.tile(self.nominal, (count, 1)),
                                                 np.tile(position, (count, 1)),
                                                 np.tile([1., 0., 0., 0.], (count, 1)), 50.)
                self.assertEqual(set(result), {"joint_pos", "body_pos_w", "body_quat_w", *VELOCITIES})
                for name, values in result.items():
                    self.assertEqual(values.dtype, np.float32)
                    shape = ((count, 29) if name.startswith("joint_") else
                             (count, 30, 4 if name == "body_quat_w" else 3))
                    self.assertEqual(values.shape, shape)
                    self.assertTrue(np.isfinite(values).all())
                for name in VELOCITIES:
                    np.testing.assert_array_equal(result[name], 0.)
                np.testing.assert_allclose(result["body_pos_w"][0, 0], position, atol=3e-8)
                np.testing.assert_allclose(result["body_quat_w"][0, 0], [1, 0, 0, 0], atol=1e-7)
                self.assertEqual(self.kinematics.data.time, 0.)

    def test_fk_and_world_body_origin_velocities_match_independent_finite_differences(self):
        q, position, quaternion, fps = self.motion()
        result = self.kinematics.frames(q, position, quaternion, fps)
        reference = [self.reference(*pose) for pose in zip(q, position, quaternion)]
        positions = np.array([data.xpos[self.bodies] for data in reference])
        rotations = np.array([data.xmat[self.bodies].reshape(30, 3, 3) for data in reference])
        np.testing.assert_allclose(result["joint_pos"], q, atol=3e-8)
        np.testing.assert_allclose(result["body_pos_w"], positions, atol=6e-8)
        np.testing.assert_allclose(result["body_quat_w"],
                                   [data.xquat[self.bodies] for data in reference], atol=6e-8)
        np.testing.assert_allclose(result["joint_vel"][1:-1], (q[2:] - q[:-2]) * fps / 2, atol=2e-8)
        linear = (positions[2:] - positions[:-2]) * fps / 2
        np.testing.assert_allclose(result["body_lin_vel_w"][1:-1], linear, atol=1e-5)
        derivative = (rotations[2:] - rotations[:-2]) * fps / 2
        skew = derivative @ rotations[1:-1].swapaxes(-1, -2)
        angular = .5 * np.stack((skew[..., 2, 1] - skew[..., 1, 2],
                                skew[..., 0, 2] - skew[..., 2, 0],
                                skew[..., 1, 0] - skew[..., 0, 1]), axis=-1)
        np.testing.assert_allclose(result["body_ang_vel_w"][1:-1], angular, atol=2e-5)
        np.testing.assert_allclose(result["body_lin_vel_w"][1:-1, 0],
                                   (position[2:] - position[:-2]) * fps / 2, atol=2e-8)
        for name in VELOCITIES:
            np.testing.assert_array_equal(result[name][[0, -1]], 0.)

    def test_names_map_joint_coordinates_and_preserve_requested_body_order(self):
        q, position, quaternion, fps = self.motion()
        expected = self.kinematics.frames(q, position, quaternion, fps)
        order = np.random.default_rng(7).permutation(29)
        other = self.kinematics_type(SCENE, [JOINT_NAMES[i] for i in order], list(BODY_NAMES)[::-1])
        result = other.frames(q[:, order], position, quaternion, fps)
        for name in expected:
            want = expected[name][:, order] if name.startswith("joint_") else expected[name][:, ::-1]
            np.testing.assert_allclose(result[name], want, atol=2e-7)

    def test_quaternion_sign_changes_and_scaling_do_not_change_motion(self):
        q, position, quaternion, fps = self.motion()
        before = quaternion.copy()
        expected = self.kinematics.frames(q, position, quaternion, fps)
        changed = quaternion * np.where(np.arange(len(q)) % 2, -2., 3.)[:, None]
        changed_before = changed.copy()
        result = self.kinematics.frames(q, position, changed, fps)
        for name in expected:
            if name == "body_quat_w":
                np.testing.assert_allclose(abs(np.sum(result[name] * expected[name], axis=-1)), 1., atol=2e-7)
            else:
                np.testing.assert_allclose(result[name], expected[name], atol=2e-7)
        np.testing.assert_array_equal(quaternion, before)
        np.testing.assert_array_equal(changed, changed_before)

    def test_rejects_invalid_inputs(self):
        q, position, quaternion, fps = self.motion()
        for args in ((q[:0], position[:0], quaternion[:0], fps),
                     (q[:, :-1], position, quaternion, fps),
                     (q, position[:-1], quaternion, fps),
                     (q, position, np.zeros_like(quaternion), fps),
                     (q * np.nan, position, quaternion, fps),
                     (q, position, quaternion, 0.), (q, position, quaternion, np.inf)):
            with self.subTest(shapes=[np.shape(value) for value in args]):
                with self.assertRaises(ValueError):
                    self.kinematics.frames(*args)
        with self.assertRaises(ValueError):
            self.kinematics.nominal_root_position(np.zeros(28))
        for joints, bodies in ((list(JOINT_NAMES)[:-1], list(BODY_NAMES)),
                                (["missing_joint", *JOINT_NAMES[1:]], list(BODY_NAMES)),
                                (list(JOINT_NAMES), ["missing_body"])):
            with self.assertRaises(ValueError):
                self.kinematics_type(SCENE, joints, bodies)


if __name__ == "__main__":
    unittest.main()
