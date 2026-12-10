from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_motion_library.py"
SPEC = importlib.util.spec_from_file_location("prepare_motion_library", SCRIPT)
motion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(motion)


class MotionLibraryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def create_clip(self, name="idle", **changes):
        frames = 5
        generator = np.random.default_rng(42)
        arrays = {
            "fps": np.array([50.0], dtype=np.float32),
            "joint_names": np.array(motion.JOINT_NAMES, dtype=object),
            "joint_pos": generator.normal(size=(frames, 29)).astype(np.float32),
            "joint_vel": generator.normal(size=(frames, 29)).astype(np.float64),
            "body_pos_w": generator.normal(size=(frames, 30, 3)).astype(np.float32),
            "body_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 30, 1)),
            "body_lin_vel_w": generator.normal(size=(frames, 30, 3)).astype(np.float32),
            "body_ang_vel_w": generator.normal(size=(frames, 30, 3)).astype(np.float32),
            "robot": np.array({"unused": "object metadata"}, dtype=object),
        }
        arrays.update(changes)
        path = self.root / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        return path, arrays

    def test_original_numeric_values_remain_identical_and_no_pickle_is_saved(self):
        source, original = self.create_clip()
        source_hash = motion.sha256(source)
        output = self.root / "library"
        report = motion.prepare_library([source], output)
        self.assertEqual(motion.sha256(source), source_hash)
        with np.load(output / source.name, allow_pickle=False) as prepared:
            self.assertEqual(set(prepared.files), {*motion.RUNTIME_ARRAYS, "fps", "joint_names", "body_names"})
            for name in motion.RUNTIME_ARRAYS:
                np.testing.assert_array_equal(prepared[name], original[name])
                np.testing.assert_array_equal(prepared[name][-1], original[name][-1])
                self.assertEqual(prepared[name].dtype, original[name].dtype)
            self.assertTrue(all(not prepared[name].dtype.hasobject for name in prepared.files))
            self.assertEqual(prepared["joint_names"].dtype.kind, "S")
            self.assertEqual(prepared["body_names"].dtype.kind, "S")
        saved = json.loads((output / motion.MANIFEST).read_text())
        self.assertEqual(saved, report)
        self.assertEqual(saved["clips"][0]["source_sha256"], source_hash)
        self.assertTrue(saved["clips"][0]["body_names_assumed_canonical"])
        for filename, details in saved["files"].items():
            self.assertEqual(motion.sha256(output / filename), details["sha256"])
            self.assertEqual((output / filename).stat().st_size, details["size"])
        self.assertEqual(yaml.safe_load((output / "manifest.yaml").read_text())["default"], "idle")

    def test_bytes_and_unicode_names_and_explicit_default(self):
        first, _ = self.create_clip("first", joint_names=np.array(motion.JOINT_NAMES, dtype="S"),
                                    body_names=np.array(motion.BODY_NAMES, dtype="U"))
        second, _ = self.create_clip("second", joint_names=np.array(motion.JOINT_NAMES, dtype="U"),
                                     body_names=np.array(motion.BODY_NAMES, dtype="S"))
        report = motion.prepare_library([first, second], self.root / "library", default="second.npz")
        self.assertEqual(report["default"], "second")
        self.assertFalse(report["clips"][0]["body_names_assumed_canonical"])

    def test_bad_fps_shapes_body_names_nan_and_joint_order_are_rejected(self):
        wrong_joints = list(motion.JOINT_NAMES)
        wrong_joints[:2] = wrong_joints[1::-1]
        wrong_bodies = list(motion.BODY_NAMES)
        wrong_bodies[:2] = wrong_bodies[1::-1]
        cases = (
            ({"fps": np.array([60.0])}, "does not match"),
            ({"fps": np.array(["50"])}, "numeric scalar"),
            ({"joint_pos": np.zeros((5, 28), dtype=np.float32)}, "joint_pos must have shape"),
            ({"joint_vel": np.zeros((4, 29), dtype=np.float32)}, "joint_vel must have shape"),
            ({"body_pos_w": np.zeros((5, 29, 3), dtype=np.float32)}, "body_pos_w must have shape"),
            ({"body_pos_w": np.full((5, 30, 3), np.nan)}, "NaN/Inf"),
            ({"body_quat_w": np.zeros((5, 30, 4))}, "invalid quaternions"),
            ({"joint_names": np.array(wrong_joints, dtype=object)}, "joint_names order"),
            ({"body_names": np.array(wrong_bodies)}, "body_names order"),
            ({"body_names": np.array(["pelvis"] * 30)}, "Duplicate body_names"),
        )
        for index, (changes, error) in enumerate(cases):
            with self.subTest(changes=list(changes)):
                source, _ = self.create_clip(f"bad{index}", **changes)
                output = self.root / f"output{index}"
                with self.assertRaisesRegex(motion.MotionLibraryError, error):
                    motion.prepare_library([source], output)
                self.assertFalse(output.exists())

    def test_unsafe_pickled_names_are_not_executed(self):
        sentinel = self.root / "executed"

        class InvalidObject:
            def __reduce__(self):
                return Path.touch, (sentinel,)

        source, _ = self.create_clip(joint_names=np.array([InvalidObject()] * 29, dtype=object))
        with self.assertRaisesRegex(ValueError, "Disallowed pickle object"):
            motion.prepare_library([source], self.root / "unsafe")
        self.assertFalse(sentinel.exists())

    def test_duplicate_clip_names_default_and_existing_output_are_rejected(self):
        source, _ = self.create_clip()
        output = self.root / "library"
        with self.assertRaisesRegex(motion.MotionLibraryError, "Duplicate motion clip"):
            motion.prepare_library([source, source], output)
        with self.assertRaisesRegex(motion.MotionLibraryError, "Default clip"):
            motion.prepare_library([source], output, default="missing")
        output.mkdir()
        marker = output / "untouched"
        marker.write_text("preserve")
        with self.assertRaisesRegex(motion.MotionLibraryError, "refusing to overwrite"):
            motion.prepare_library([source], output)
        self.assertEqual(marker.read_text(), "preserve")

    def test_cli_runs_outside_repository(self):
        source, _ = self.create_clip()
        output = self.root / "cli_library"
        result = subprocess.run([sys.executable, str(SCRIPT), "--clip", str(source),
                                 "--output", str(output)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((output / "manifest.yaml").is_file())


if __name__ == "__main__":
    unittest.main()
