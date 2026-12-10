"""Static reference generation does not publish any robot commands."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("/home/songchao/OPTControl_env/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")


@unittest.skipUnless(MODEL.is_file(), "Standing FK integration needs the local G1 MuJoCo model")
class StandingTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "scripts/prepare_standing_tracking.py"
        assert path.is_file(), "Standing reference generator is missing"
        spec = importlib.util.spec_from_file_location("prepare_standing_tracking", path)
        cls.module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(cls.module)
        except ModuleNotFoundError as error:
            if error.name == "mujoco":
                raise unittest.SkipTest("Standing FK integration needs the mujoco Python package") from error
            raise

    def test_reference_is_static_and_matches_fixstand(self):
        q = yaml.safe_load((ROOT / "config/standing_only.yaml").read_text())["FSM"]["FixStand"]["qs"][-1]
        arrays, info = self.module.standing_arrays(MODEL, q, duration=2)
        self.assertEqual(arrays["joint_pos"].shape, (101, 29))
        np.testing.assert_allclose(arrays["joint_pos"][0], q, atol=1e-7)
        for key in ("joint_pos", "body_pos_w", "body_quat_w"):
            np.testing.assert_array_equal(arrays[key], np.broadcast_to(arrays[key][0], arrays[key].shape))
        for key in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            self.assertTrue(np.all(arrays[key] == 0))
        self.assertAlmostEqual(info["lowest_foot_collision_z_m"], 0.0, places=6)
        self.assertGreater(info["pelvis_height_m"], .65)
        self.assertLess(info["pelvis_height_m"], .9)

    def test_package_is_strictly_checked_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "standing"
            self.module.prepare(output, model_path=MODEL, duration=2)
            cfg = yaml.safe_load((output / "controller.yaml").read_text())
            self.assertEqual(cfg["FSM"]["Wbc_Tracking"]["deadman"], "")
            self.assertFalse(cfg["safety"]["require_held_deadman"])
            self.assertEqual(cfg["FSM"]["Wbc_Tracking"]["initial_pose_tolerance"], .6)
            self.assertEqual(cfg["FSM"]["Wbc_Tracking"]["pose_clips"], {})
            self.assertEqual(cfg["FSM"]["Wbc_Tracking"]["end_state"], "Hold")
            self.assertTrue(cfg["FSM"]["Wbc_Tracking"]["auto_play_on_entry"])
            self.assertEqual(cfg["FSM"]["Passive"]["transitions"]["FixStand"], "LT + up")
            self.assertEqual(cfg["FSM"]["FixStand"]["transitions"]["Wbc_Tracking"], "RT + A")
            self.assertTrue((output / "motions/motion_manifest.json").is_file())
            self.assertTrue((output / "reference_info.json").is_file())
            with self.assertRaises(FileExistsError):
                self.module.prepare(output, model_path=MODEL, duration=2)

    def test_invalid_duration_is_rejected(self):
        for duration in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                self.module.standing_arrays(MODEL, [0] * 29, duration=duration)


if __name__ == "__main__":
    unittest.main()
