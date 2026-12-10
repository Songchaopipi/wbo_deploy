"""Offline parity against original PyTorch WBOMDP, without training imports.

The committed fixture uses ckpt_012000's exported WBO pack and canonical
idle_vigilance_start_R_001__A502_M. Only the pelvis fields are needed. Golden
values were generated on CPU by the original WBOMDP.obs/goal, with zero xi;
the unused FK import was stubbed, so no IsaacLab application was started.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "supermimic_features.py"
FIXTURE = Path(__file__).parent / "fixtures" / "supermimic_feature_parity.npz"
MOTION_KEYS = ("fps", "joint_names", "body_names", "joint_pos", "joint_vel",
               "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
WBO_KEYS = ("theta", "q_mean", "q_scale", "joint_names", "poly_degree", "so3_jacobian")


class SuperMimicFeaturesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("supermimic_features", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.features_type = module.SuperMimicFeatures
        with np.load(FIXTURE, allow_pickle=False) as data:
            cls.golden = {key: data[key].copy() for key in data.files}
        cls.config = json.loads(str(cls.golden["config_json"].item()))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.motion_path = Path(self.temp.name) / "motion.npz"
        self.wbo_path = Path(self.temp.name) / "wbo.npz"
        self.motion = {key: self.golden["motion_" + key].copy() for key in MOTION_KEYS}
        self.wbo = {key: self.golden["wbo_" + key].copy() for key in WBO_KEYS}
        self.write_assets()

    def write_assets(self):
        np.savez_compressed(self.motion_path, **self.motion)
        np.savez_compressed(self.wbo_path, **self.wbo)

    def features(self):
        return self.features_type(self.config, self.wbo_path, self.motion_path)

    def snapshot(self, index):
        return {key: self.golden["snapshot_" + key][index].copy()
                for key in ("q", "dq", "quat", "gyro")}

    def assert_parity(self, actual, expected):
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=2e-6)

    def test_observations_match_original_mdp_on_actual_snapshots(self):
        features = self.features()
        for i, frame in enumerate(self.golden["frames"]):
            with self.subTest(frame=int(frame)):
                self.assert_parity(features.observation(self.snapshot(i), int(frame),
                                                       self.golden["previous_action"][i]),
                                   self.golden["observations"][i])

    def test_goals_match_original_mdp_including_future_clamping(self):
        features = self.features()
        for frame, expected in zip(self.golden["frames"], self.golden["goals"]):
            with self.subTest(frame=int(frame)):
                self.assert_parity(features.goal(int(frame)), expected)
        # Source mat_to_6d interleaves the first two columns row by row.
        self.assertFalse(np.array_equal(self.golden["goals"][0, 3:9],
                                       self.golden["goals"][0, 3:9].reshape(3, 2).T.ravel()))

    def test_reference_properties_preserve_world_velocities_and_normalize_quaternions(self):
        features = self.features()
        self.assertEqual(features.num_frames, len(self.motion["joint_pos"]))
        self.assertEqual(features.dt, .02)
        for name, key in (("q", "joint_pos"), ("dq", "joint_vel")):
            np.testing.assert_array_equal(getattr(features, name), self.motion[key])
        for name, key in (("root_p", "body_pos_w"), ("root_v", "body_lin_vel_w"),
                          ("root_w", "body_ang_vel_w")):
            np.testing.assert_array_equal(getattr(features, name), self.motion[key][:, 0])
        np.testing.assert_allclose(np.linalg.norm(features.root_quat, axis=-1), 1, atol=2e-7)
        original_goal = features.goal(0)
        self.motion["body_quat_w"] *= np.float32(1.0002)
        self.write_assets()
        self.assert_parity(self.features().goal(0), original_goal)

    def test_joint_names_and_pelvis_name_determine_order_not_array_positions(self):
        generator = np.random.default_rng(430)
        order = generator.permutation(29)
        for key in ("joint_pos", "joint_vel"):
            self.motion[key] = self.motion[key][:, order]
        self.motion["joint_names"] = self.motion["joint_names"][order]
        self.motion["body_names"] = np.array([b"torso_link", b"pelvis"])
        for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            self.motion[key] = np.concatenate((self.motion[key] * 0, self.motion[key]), axis=1)
        self.write_assets()
        features = self.features()
        np.testing.assert_array_equal(features.q, self.golden["motion_joint_pos"])
        self.assert_parity(features.goal(382), self.golden["goals"][3])

    def test_terminal_hold_only_zeros_final_cached_velocities_and_preserves_pose(self):
        features = self.features()
        before = {key: getattr(features, key).copy()
                  for key in ("q", "dq", "root_p", "root_quat", "root_v", "root_w")}
        self.assertIsNone(features.freeze_terminal_reference())
        for key in ("q", "root_p", "root_quat"):
            np.testing.assert_array_equal(getattr(features, key), before[key])
        for key in ("dq", "root_v", "root_w"):
            np.testing.assert_array_equal(getattr(features, key)[:-1], before[key][:-1])
            np.testing.assert_array_equal(getattr(features, key)[-1], 0)
        for i, frame in enumerate(self.golden["frames"]):
            with self.subTest(frame=int(frame)):
                self.assert_parity(features.goal(int(frame)), self.golden["held_goals"][i])
                self.assert_parity(features.observation(self.snapshot(i), int(frame),
                                                       self.golden["previous_action"][i]),
                                   self.golden["observations"][i])
        features.freeze_terminal_reference()
        self.assert_parity(features.goal(features.num_frames + 100), self.golden["held_goals"][-1])

    def test_rejects_incompatible_motion_and_wbo_instead_of_silent_conversion(self):
        for key, value in (("fps", np.array([30.])),
                           ("body_names", np.array([b"torso_link"])),
                           ("joint_names", np.repeat(b"bad_joint", 29))):
            with self.subTest(key=key):
                original = self.motion[key]
                self.motion[key] = value
                self.write_assets()
                with self.assertRaises(ValueError):
                    self.features()
                self.motion[key] = original
        self.motion["joint_names"] = self.motion["joint_names"].astype(object)
        self.write_assets()
        with self.assertRaises(ValueError):
            self.features()
        self.motion["joint_names"] = self.golden["motion_joint_names"]
        for key, value in (("poly_degree", np.array(4)), ("so3_jacobian", np.array("right")),
                           ("q_scale", np.zeros_like(self.wbo["q_scale"]))):
            with self.subTest(key=key):
                original = self.wbo[key]
                self.wbo[key] = value
                self.write_assets()
                with self.assertRaises(ValueError):
                    self.features()
                self.wbo[key] = original

    def test_runtime_import_and_feature_evaluation_are_numpy_only(self):
        code = r'''
import builtins, importlib.util, json, sys
import numpy as np
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "isaaclab", "isaacsim", "supermimic"}:
        raise AssertionError("Forbidden runtime import: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
spec = importlib.util.spec_from_file_location("features", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with np.load(sys.argv[4], allow_pickle=False) as fixture:
    features = module.SuperMimicFeatures(json.loads(str(fixture["config_json"].item())),
                                       sys.argv[2], sys.argv[3])
    snapshot = {key: fixture["snapshot_" + key][0] for key in ("q", "dq", "quat", "gyro")}
    assert features.observation(snapshot, 0, fixture["previous_action"][0]).shape == (99,)
    assert features.goal(0).shape == (730,)
    features.freeze_terminal_reference()
    assert np.isfinite(features.goal(features.num_frames + 10)).all()
'''
        result = subprocess.run([sys.executable, "-I", "-c", code, str(SCRIPT),
                                 str(self.wbo_path), str(self.motion_path), str(FIXTURE)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_packaged_assets_match_golden_when_available(self):
        params = ROOT / "config" / "policy" / "supermimic_wbo_recovery_12000" / "params"
        clip = ROOT / "config" / "clips" / "supermimic_wbo_recovery_12000" / "motions" / (
            "idle_vigilance_start_R_001__A502_M.npz")
        if not (params / "config.json").is_file() or not clip.is_file():
            self.skipTest("Main has not packaged the deployment assets yet")
        config = json.loads((params / "config.json").read_text())
        features = self.features_type(config, params / config["wbo_model_file"], clip)
        self.assert_parity(features.goal(0), self.golden["goals"][0])


if __name__ == "__main__":
    unittest.main()
