from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/sim_tracking_start.py"
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


class SimTrackingStartTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "Missing sim_tracking_start implementation")
        spec = importlib.util.spec_from_file_location("sim_tracking_start", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.suite = self.root / "suite"
        self.group = self.suite / "carry"
        self.motions = self.group / "motions"
        self.motions.mkdir(parents=True)
        self.motion_path = self.motions / "reference.npz"
        self.policy_path = self.group / "wbo/params/config.yaml"
        self.policy_path.parent.mkdir(parents=True)
        self.arrays = {
            "joint_names": np.array(JOINT_NAMES, dtype="S"),
            "body_names": np.array(["torso_link", "pelvis", "left_knee_link"]),
            "joint_pos": np.arange(58, dtype=np.float32).reshape(2, 29) / 32,
            "joint_vel": np.arange(58, dtype=np.float64).reshape(2, 29) / 8 - 2,
            "body_pos_w": np.arange(18, dtype=np.float64).reshape(2, 3, 3),
            "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (2, 3, 1)),
            "body_lin_vel_w": np.arange(18, dtype=np.float32).reshape(2, 3, 3) / 4,
            "body_ang_vel_w": np.arange(18, dtype=np.float64).reshape(2, 3, 3) / 8,
        }
        self.arrays["body_pos_w"][0, 1] = [12.0, -4.0, 0.73]
        self.arrays["body_quat_w"][0, 1] = np.array([0.8, 0.4, -0.2, 0.4]) * 1.01
        self.policy = {
            "joint_names": JOINT_NAMES,
            "stiffness": [40.0 + i for i in range(29)],
            "damping": [1.0 + i / 8 for i in range(29)],
            "tracking": {"anchor_body_name": "torso_link"},
        }
        self.save_motion()
        self.save_policy()
        self.controller = {
            "policy_dir": "config/comparisons/example/carry/wbo",
            "clips_dir": "config/comparisons/example/carry/motions",
            "clips_manifest": "manifest_2.yaml",
            "safety": {"state_timeout_s": 0.1, "policy_timeout_s": 0.1,
                       "policy_startup_timeout_s": 0.5, "require_tick_progress": True,
                       "max_joint_velocity": 35.0, "max_base_angular_velocity": 20.0,
                       "max_temperature": 80.0, "max_target_velocity": 8.0,
                       "damping_kd": 3.0},
            "FSM": {
                "_": {"Passive": {"id": 1}, "FixStand": {"id": 2},
                      "Wbc_Tracking": {"id": 3, "type": "WbcTracking"}},
                "Passive": {"transitions": {"FixStand": "LT + up.on_pressed"},
                            "kd": [3] * 29},
                "FixStand": {"ts": [0, 1, 2], "qs": [[], [0.2] * 29, [0.3] * 29],
                             "kp": [100] * 29, "kd": [2] * 29,
                             "transitions": {"Passive": "LT + B.on_pressed",
                                             "Wbc_Tracking": "RT + A.on_pressed"}},
                "Wbc_Tracking": {
                    "policy_dir": "config/comparisons/example/carry/wbo",
                    "clips_dir": "config/comparisons/example/carry/motions",
                    "clips_manifest": "manifest_2.yaml",
                    "transitions": {"Passive": "LT + B.on_pressed"},
                    "deadman": "RB", "clip_play": "A.on_pressed", "clip_stop": "X.on_pressed",
                    "initial_pose_tolerance": 0.6, "max_reference_tilt_error": 0.9,
                    "terminal_hold_s": 0.5, "terminal_timeout_s": 3.0,
                    "end_state": "FixStand", "time_start": 0.0,
                    "pd_torque_clipping": {"enabled": True, "fraction": 0.8,
                                           "joint_max_torque": [80.0] * 29},
                },
            },
        }
        self.controller_path = self.group / "wbo_2.yaml"
        self.controller_path.write_text(yaml.safe_dump(self.controller))
        catalog = {"groups": {"carry": {"library": "carry/motions", "clips": [
            {"rank": 2, "file": "carry/motions/reference.npz"},
            {"rank": 1, "file": "carry/motions/not_selected.npz"},
        ]}}}
        (self.suite / "catalog.json").write_text(json.dumps(catalog))
        (self.suite / "suite_manifest.json").write_text('{"must": "not change"}\n')
        (self.motions / "manifest_2.yaml").write_text("default: reference\n")
        self.output = self.root / "runtime"

    def save_motion(self):
        np.savez(self.motion_path, **self.arrays)

    def save_policy(self):
        self.policy_path.write_text(yaml.safe_dump(self.policy))

    def load(self):
        return self.module.load_initial_state(self.motion_path, self.policy_path)

    def prepare(self, output=None):
        return self.module.prepare_sim_start(self.suite, "carry", "wbo", 2,
                                             self.output if output is None else output)

    def snapshot(self):
        return {str(path.relative_to(self.suite)): path.read_bytes()
                for path in self.suite.rglob("*") if path.is_file()}

    def test_exact_first_frame_state_and_world_velocities_without_source_mutation(self):
        before = self.snapshot()
        state = self.load()
        self.assertEqual(set(state), {"joint_names", "joint_pos", "joint_vel",
                         "root_position_w", "root_quaternion_wxyz", "root_linear_velocity_w",
                         "root_angular_velocity_w", "policy_stiffness", "policy_damping"})
        self.assertEqual(state["joint_names"], JOINT_NAMES)
        self.assertEqual(state["joint_pos"], [i / 32 for i in range(29)])
        self.assertEqual(state["joint_vel"], [i / 8 - 2 for i in range(29)])
        self.assertEqual(state["root_position_w"], [0.0, 0.0, 0.73])
        np.testing.assert_allclose(state["root_quaternion_wxyz"], [0.8, 0.4, -0.2, 0.4])
        self.assertAlmostEqual(np.linalg.norm(state["root_quaternion_wxyz"]), 1.0)
        self.assertEqual(state["root_linear_velocity_w"], [0.75, 1.0, 1.25])
        self.assertEqual(state["root_angular_velocity_w"], [0.375, 0.5, 0.625])
        self.assertEqual(state["policy_stiffness"], self.policy["stiffness"])
        self.assertEqual(state["policy_damping"], self.policy["damping"])
        self.assertEqual(yaml.safe_load(yaml.safe_dump(state)), state)
        self.assertEqual(self.snapshot(), before)

    def test_unicode_joint_names_and_byte_body_names_are_supported(self):
        self.arrays["joint_names"] = np.array(JOINT_NAMES, dtype="U")
        self.arrays["body_names"] = np.array(["torso_link", "pelvis", "left_knee_link"], dtype="S")
        self.save_motion()
        self.assertEqual(self.load()["joint_names"], JOINT_NAMES)

    def test_missing_pelvis_is_rejected_instead_of_using_anchor_body(self):
        self.arrays["body_names"][1] = "waist_link"
        self.save_motion()
        with self.assertRaisesRegex(ValueError, "pelvis"):
            self.load()

    def test_missing_or_noncanonical_joint_and_body_names_are_rejected(self):
        for field in ("joint_names", "body_names"):
            original = self.arrays[field]
            for invalid in (None, original[::-1] if field == "joint_names" else original[:1],
                            np.repeat(original[:1], len(original))):
                with self.subTest(field=field, invalid=invalid):
                    if invalid is None:
                        self.arrays.pop(field)
                    else:
                        self.arrays[field] = invalid
                    self.save_motion()
                    with self.assertRaises(ValueError):
                        self.load()
                    self.arrays[field] = original

    def test_nonfinite_joint_positions_and_velocities_are_rejected(self):
        for field in ("joint_pos", "joint_vel"):
            for invalid in (np.nan, np.inf, -np.inf):
                with self.subTest(field=field, invalid=invalid):
                    original = self.arrays[field][0, 7]
                    self.arrays[field][0, 7] = invalid
                    self.save_motion()
                    with self.assertRaisesRegex(ValueError, field):
                        self.load()
                    self.arrays[field][0, 7] = original

    def test_nonfinite_root_state_is_rejected_even_when_xy_would_be_zeroed(self):
        for field in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            with self.subTest(field=field):
                original = self.arrays[field][0, 1, 0]
                self.arrays[field][0, 1, 0] = np.nan
                self.save_motion()
                with self.assertRaisesRegex(ValueError, field):
                    self.load()
                self.arrays[field][0, 1, 0] = original

    def test_zero_and_badly_scaled_quaternions_are_rejected(self):
        for quaternion in ([0.0] * 4, [2.0, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]):
            with self.subTest(quaternion=quaternion):
                self.arrays["body_quat_w"][0, 1] = quaternion
                self.save_motion()
                with self.assertRaisesRegex(ValueError, "quaternion"):
                    self.load()

    def test_empty_frames_and_mismatched_motion_shapes_are_rejected(self):
        fields = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                  "body_lin_vel_w", "body_ang_vel_w")
        for field in fields:
            original = self.arrays[field]
            for invalid in (original[:0], original[:1], original[..., :-1],
                            original.astype(np.int32)):
                with self.subTest(field=field, shape=invalid.shape, dtype=invalid.dtype):
                    self.arrays[field] = invalid
                    self.save_motion()
                    with self.assertRaises(ValueError):
                        self.load()
                    self.arrays[field] = original

    def test_policy_pd_vectors_require_29_finite_nonnegative_values(self):
        for field in ("stiffness", "damping"):
            original = self.policy[field]
            for invalid in ([1.0] * 28, [[1.0]] * 29, 1.0,
                            [np.nan] * 29, [np.inf] * 29, [-1.0] * 29):
                with self.subTest(field=field, invalid=invalid):
                    self.policy[field] = invalid
                    self.save_policy()
                    with self.assertRaisesRegex(ValueError, field):
                        self.load()
                    self.policy[field] = original

    def test_actor_joint_order_must_match_motion_and_sdk_order(self):
        self.policy["joint_names"] = JOINT_NAMES[::-1]
        self.save_policy()
        with self.assertRaisesRegex(ValueError, "joint_names"):
            self.load()

    def test_preparation_keeps_final_reference_active_without_changing_motion_safety(self):
        before = self.snapshot()
        controller_path, init_path = self.prepare()
        self.assertIsInstance(controller_path, Path)
        self.assertIsInstance(init_path, Path)
        self.assertEqual(controller_path.parent, self.output)
        self.assertEqual(init_path.parent, self.output)
        self.assertNotEqual(controller_path, init_path)
        state = yaml.safe_load(init_path.read_text())
        self.assertEqual(state, self.load())
        expected = copy.deepcopy(self.controller)
        expected["FSM"]["FixStand"]["qs"][-1] = [i / 32 for i in range(29)]
        expected["FSM"]["Wbc_Tracking"]["end_state"] = "Hold"
        expected["FSM"]["Wbc_Tracking"]["deadman"] = ""
        expected["safety"]["require_held_deadman"] = False
        expected["FSM"]["Passive"]["transitions"]["FixStand"] = "LT + up"
        expected["FSM"]["FixStand"]["transitions"]["Wbc_Tracking"] = "RT + A"
        for section in (expected, expected["FSM"]["Wbc_Tracking"]):
            section["policy_dir"] = str(self.group / "wbo")
            section["clips_dir"] = str(self.motions)
            section["clips_manifest"] = str(self.motions / "manifest_2.yaml")
        self.assertEqual(yaml.safe_load(controller_path.read_text()), expected)
        self.assertEqual(self.snapshot(), before)

    def test_source_local_robot_and_policy_defaults_are_copied_byte_for_byte(self):
        for filename in ("robot_defaults.yaml", "policy_defaults.yaml"):
            (self.group / filename).write_text("# exact local defaults\npd_torque_clipping:\n  fraction: 0.4\n")
        before = self.snapshot()
        controller_path, _ = self.prepare()
        for filename in ("robot_defaults.yaml", "policy_defaults.yaml"):
            self.assertEqual((controller_path.parent / filename).read_bytes(),
                             (self.group / filename).read_bytes())
        self.assertEqual(self.snapshot(), before)

    def test_preparation_needs_only_catalog_clip_rank_and_suite_relative_file(self):
        catalog_path = self.suite / "catalog.json"
        catalog = json.loads(catalog_path.read_text())
        catalog["groups"]["carry"].pop("library")
        catalog_path.write_text(json.dumps(catalog))
        controller_path, _ = self.prepare()
        controller = yaml.safe_load(controller_path.read_text())
        self.assertEqual(controller["clips_dir"], str(self.motions))

    def test_missing_local_defaults_do_not_pick_up_ancestor_overrides(self):
        for filename in ("robot_defaults.yaml", "policy_defaults.yaml"):
            (self.suite / filename).write_text("pd_torque_clipping: {fraction: 0.01}\n")
            (self.root / filename).write_text("pd_torque_clipping: {enabled: false}\n")
        controller_path, _ = self.prepare()
        for filename in ("robot_defaults.yaml", "policy_defaults.yaml"):
            self.assertFalse((controller_path.parent / filename).exists())

    def test_invalid_state_leaves_no_runtime_artifacts(self):
        self.arrays["joint_vel"][0, 0] = np.nan
        self.save_motion()
        before = self.snapshot()
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(), before)

    def test_output_inside_source_suite_is_rejected_without_mutation(self):
        before = self.snapshot()
        with self.assertRaises(ValueError):
            self.prepare(self.group / "runtime")
        self.assertEqual(self.snapshot(), before)

    def test_existing_runtime_files_and_defaults_are_not_overwritten(self):
        self.output.mkdir()
        marker = self.output / "robot_defaults.yaml"
        marker.write_text("must not silently become the runtime defaults\n")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(marker.read_text(), "must not silently become the runtime defaults\n")


if __name__ == "__main__":
    unittest.main()
