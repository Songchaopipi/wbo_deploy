from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    path = ROOT / "scripts" / f"{name}.py"
    assert path.is_file(), f"Missing implementation: {path.name}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ComparisonSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def selection(self, **changes):
        rows = [{"pair_id": "advanced_tracking_20260927", "rank": str(i),
                 "clip": f"spin_{i}", "reference_file": str(self.root / f"spin_{i}.npz"),
                 "reference_sha256": "a"*64, "binary_checkpoint": "/bf/model_26000.pt",
                 "wbo_checkpoint": "/wbo/model_29999.pt", "binary_task": "Wbc-G1-BinaryFailure",
                 "wbo_task": "Wbc-G1-WBO-Tracking", "evaluation_kind": "historical_20260927"}
                for i in range(1, 6)]
        rows[-1].update(changes)
        path = self.root / "selection.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_five_ranked_references_share_the_same_checkpoint_pair(self):
        m = load("prepare_tracking_comparisons")
        groups = m.load_selection(self.selection())
        self.assertEqual(list(groups), ["advanced_tracking"])
        self.assertEqual([r["clip"] for r in groups["advanced_tracking"]], [f"spin_{i}" for i in range(1, 6)])

    def test_mixed_checkpoints_duplicate_motions_and_incomplete_rank_are_rejected(self):
        m = load("prepare_tracking_comparisons")
        for changes in ({"wbo_checkpoint": "/other/model_29999.pt"}, {"clip": "spin_1"}, {"rank": "4"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                m.load_selection(self.selection(**changes))

    def test_existing_suite_is_never_overwritten(self):
        m = load("prepare_tracking_comparisons")
        output = self.root / "existing"
        output.mkdir()
        sentinel = output / "user_data"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            m.prepare_comparisons(self.selection(), output)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_config_keeps_passive_first_and_preserves_safety_and_template(self):
        m = load("prepare_tracking_comparisons")
        template = {"FSM": {"_": {"Passive": {"id": 1}, "FixStand": {"id": 2},
                                   "Wbc_Tracking": {"id": 3}},
                             "Wbc_Tracking": {"deadman": "RB", "initial_pose_tolerance": .6}},
                    "safety": {"require_tick_progress": True}}
        config = m.controller_config(template, "policy", "motions", "manifest_2.yaml")
        self.assertEqual(list(config["FSM"]["_"]), ["Passive", "FixStand", "Wbc_Tracking"])
        self.assertTrue(config["safety"]["require_tick_progress"])
        self.assertEqual(config["FSM"]["Wbc_Tracking"]["deadman"], "RB")
        self.assertEqual(config["FSM"]["Wbc_Tracking"]["initial_pose_tolerance"], .6)
        self.assertNotIn("policy_dir", template)
        config["safety"]["require_tick_progress"] = False
        self.assertTrue(template["safety"]["require_tick_progress"])


class ComparisonLauncherTest(unittest.TestCase):
    def test_training_pd_execution_is_explicit_and_simulation_only(self):
        m = load("run_tracking_comparison")
        sim = m.controller_command(Path("/suite"), "carry", "wbo", 1, mode="sim")
        self.assertIn("--sim-reference-start", sim)
        for mode in ("preflight", "real"):
            command = m.controller_command(Path("/suite"), "carry", "wbo", 1,
                mode=mode, network="eth0", allow_hardware=True)
            self.assertNotIn("--sim-reference-start", command)

    def test_hashing_does_not_require_python_311_file_digest(self):
        m = load("run_tracking_comparison")
        with mock.patch.object(m.hashlib, "file_digest", create=True, side_effect=AssertionError("Python 3.10")):
            self.assertEqual(len(m.sha256(ROOT / "config/standing_only.yaml")), 64)

    def test_runtime_library_path_matches_onboard_arm_architecture(self):
        m = load("run_tracking_comparison")
        with mock.patch("platform.machine", return_value="aarch64"):
            environment = m.runtime_environment()
        self.assertIn("onnxruntime-linux-aarch64-1.22.0/lib", environment["LD_LIBRARY_PATH"])

    def test_offline_is_strict_and_does_not_enable_transport(self):
        m = load("run_tracking_comparison")
        command = m.controller_command(Path("/suite"), "advanced_tracking", "wbo", 3,
                                       mode="preflight", binary=Path("/ctrl"))
        self.assertIn("--preflight", command)
        self.assertIn("--real-robot", command)
        self.assertNotIn("eth0", command)
        self.assertIn("wbo_3.yaml", " ".join(command))

    def test_real_requires_explicit_hardware_acknowledgement_and_nonloopback_nic(self):
        m = load("run_tracking_comparison")
        for options in ({}, {"network": "eth0"}, {"network": "lo", "allow_hardware": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                m.controller_command(Path("/suite"), "carry", "non_wbo", 1,
                                     mode="real", binary=Path("/ctrl"), **options)
        command = m.controller_command(Path("/suite"), "carry", "non_wbo", 1,
                                       mode="real", binary=Path("/ctrl"), network="eth0", allow_hardware=True)
        self.assertIn("--real-robot", command)
        self.assertNotIn("--preflight", command)

    def test_simulation_cannot_use_a_hardware_nic_and_invalid_clip_is_rejected(self):
        m = load("run_tracking_comparison")
        with self.assertRaises(ValueError):
            m.controller_command(Path("/suite"), "carry", "wbo", 1,
                                 mode="sim", binary=Path("/ctrl"), network="eth0")
        with self.assertRaises(ValueError):
            m.controller_command(Path("/suite"), "carry", "wbo", 0,
                                 mode="preflight", binary=Path("/ctrl"))

    def test_bad_simulation_duration_is_rejected_before_any_package_or_transport(self):
        m = load("run_tracking_comparison")
        for duration in ("-1", "nan", "inf"):
            with self.subTest(duration=duration):
                with mock.patch.object(m, "verify_suite", side_effect=AssertionError("Package should not be read")):
                    self.assertEqual(m.main(["carry", "wbo", "--mode", "sim", "--duration", duration,
                                             "--suite", "/nonexistent-suite"]), 2)

    def test_auto_demo_requires_headless_before_starting_transport(self):
        m = load("run_tracking_comparison")
        with mock.patch.object(m, "verify_suite", side_effect=AssertionError("Package should not be read")):
            self.assertEqual(m.main(["carry", "wbo", "--mode", "sim", "--auto-demo"]), 2)

    def test_suite_integrity_rejects_modified_files_and_path_traversal(self):
        m = load("run_tracking_comparison")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "catalog.json"
            data.write_text('{"groups": {}}')
            manifest = {"schema_version": "wbc_tracking_comparisons_v1", "files": {
                "catalog.json": {"sha256": m.sha256(data), "size": data.stat().st_size}}}
            (root / "suite_manifest.json").write_text(json.dumps(manifest))
            m.verify_suite(root)
            data.write_text("modified")
            with self.assertRaises(ValueError):
                m.verify_suite(root)
            manifest["files"] = {"../outside": {"sha256": "a"*64, "size": 1}}
            (root / "suite_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                m.verify_suite(root)


if __name__ == "__main__":
    unittest.main()
