from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "advanced_locomotion": "advanced_locomotion_bf/2026-08-12_12-15-34/model_26000.pt",
    "dancing": "dancing_bf/2026-08-08_13-34-44/model_19999.pt",
    "carry": "carry_binary/2026-08-06_16-47-22_continue_10k/model_20999.pt",
    "lafan_binary": "wbc_g1_binary/2026-07-29_05-09-13_from_scratch_10k_no_fallandgetup/model_5000.pt",
    "lafan_full_only": "wbc_g1/2026-07-28_07-11-24/model_20000.pt",
    "pick_place": "pick_place_binary/2026-08-06_23-59-11/model_19999.pt",
}
SOURCES = {
    "advanced_locomotion": "seed_by_class/locomotion/advanced_locomotion/npz",
    "dancing": "seed_by_class/dances/dancing/npz",
    "carry": "seed_object_by_class/object/carry/npz",
    "pick_place": "seed_object_by_class/object/pick_place/npz",
}
FALLS = (
    "fallAndGetUp1_subject1", "fallAndGetUp1_subject4", "fallAndGetUp1_subject5",
    "fallAndGetUp2_subject2", "fallAndGetUp2_subject3", "fallAndGetUp3_subject1",
)


class TrackingPairingsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        research = Path(self.temp.name)
        self.wbc = research / "Whole_body_tracking/wbc-mjlab"
        self.deploy = research / "Whole_body_tracking/wbc-g1-deploy"
        self.data = self.wbc / "data/g1"
        self.motions = {
            group: self.write(self.data / directory / "same_name.npz", b"raw motion")
            for group, directory in SOURCES.items()
        }
        self.lafan = [self.write(self.data / "lafan/npz" / f"walk_{i:02d}.npz")
                      for i in range(34)]
        self.falls = [self.write(self.data / "lafan/npz" / f"{name}.npz") for name in FALLS]
        self.bundle("carry/carry.npz", [self.motions["carry"]])
        self.bundle("lafan/lafan_no_fallandgetup.npz", self.lafan)
        self.bundle("lafan/lafan.npz", self.lafan + self.falls)
        selectors = {
            "advanced_locomotion": "data/g1/seed_by_class/locomotion/advanced_locomotion",
            "dancing": "data/g1/seed_by_class/dances/dancing",
            "carry": "data/g1/carry/carry.npz",
            "lafan_binary": "data/g1/lafan/lafan_no_fallandgetup.npz",
            "lafan_full_only": str(self.data / "lafan/lafan.npz"),
            "pick_place": "data/g1/seed_object_by_class/object/pick_place/pick_place.npz",
        }
        self.checkpoints = {}
        catalog_groups = {}
        catalog_names = {"advanced_locomotion": "advanced_tracking", "lafan_binary": "lafan"}
        dims = [1, 3, 3, 3, 29, 29, 3, 3, 29, 29, 29]
        for group, relative in RUNS.items():
            ckpt = self.write(self.wbc / "logs/rsl_rl" / relative, group.encode())
            self.checkpoints[group] = ckpt
            actor_dims = dims[:5] + dims[6:] if group == "lafan_full_only" else dims
            config = {"robot_id": "g1", "action": {"action_mode": "reference_residual"},
                      "actor_observations": {f"term_{i}": {"dim": dim}
                                             for i, dim in enumerate(actor_dims)}}
            self.write(ckpt.parent / "params/config.yaml", json.dumps(config).encode())
            self.write(ckpt.parent / "params/env.yaml", json.dumps({
                "commands": {"motion": {"motion_file": selectors[group]}}}).encode())
            if group != "lafan_full_only":
                policy = {"checkpoint": str(ckpt),
                          "checkpoint_sha256": hashlib.sha256(group.encode()).hexdigest(),
                          "observation_dim": 161, "task": "Wbc-G1-BinaryFailure",
                          "orientation_observation_mode": "base"}
                catalog_groups[catalog_names.get(group, group)] = {"policies": {"non_wbo": policy}}
        catalog_groups["advanced_dynamics"] = catalog_groups["advanced_tracking"]
        self.catalog_path = self.write(self.deploy / "config/comparisons/rotation_tracking/catalog.json",
                                       json.dumps({"groups": catalog_groups}).encode())
        self.manifest = research / "supermimic_vibed/logs/eval_tracking_054000_train80_20261025/manifest.csv"
        self.training_manifest([self.motions["advanced_locomotion"], self.lafan[0],
                                research / "elsewhere/same_name.npz"])

    def write(self, path, content=b"raw"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def bundle(self, relative, paths):
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, segment_source=np.array([str(p) for p in paths], dtype=object),
                 segment_names=np.array([p.stem for p in paths], dtype=object))

    def training_manifest(self, paths):
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["dataset", "motion_id", "path"])
            writer.writeheader()
            for i, path in enumerate(paths):
                writer.writerow({"dataset": "seed", "motion_id": str(i), "path": str(path)})

    def module(self):
        path = ROOT / "evaluation/compare_tracking/pairings.py"
        self.assertTrue(path.is_file(), "pairings implementation is missing")
        spec = importlib.util.spec_from_file_location("tracking_pairings", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def build(self):
        module = self.module()
        with patch.object(module, "SUPERMIMIC_MANIFEST_COUNT", 3):
            return module.build_pairings(self.wbc, self.deploy)

    def test_six_groups_keep_exact_checkpoints_configs_and_disjoint_lafan_membership(self):
        result = self.build()
        self.assertEqual(result["dataset_root"], str(self.data))
        self.assertEqual([g["id"] for g in result["groups"]], list(RUNS))
        self.assertEqual(len(result["pairs"]), 44)
        self.assertEqual(result["total_npz_paths"], 47)
        for group in result["groups"]:
            checkpoint = self.checkpoints[group["id"]]
            self.assertEqual(group["checkpoint"], str(checkpoint))
            self.assertEqual(group["config_path"], str(checkpoint.parent / "params/config.yaml"))
            self.assertEqual(group["checkpoint_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(group["actor_dim"], 132 if group["id"] == "lafan_full_only" else 161)
        binary = [p for p in result["pairs"] if p["group"] == "lafan_binary"]
        full = [p for p in result["pairs"] if p["group"] == "lafan_full_only"]
        self.assertEqual(len(binary), 34)
        self.assertEqual({p["motion_name"] for p in full}, set(FALLS))
        self.assertFalse({p["path"] for p in binary} & {p["path"] for p in full})
        for pair in result["pairs"]:
            self.assertEqual(pair["id"], f'{pair["group"]}/{pair["motion_name"]}')
            self.assertTrue(Path(pair["path"]).is_absolute())
            self.assertEqual(pair["checkpoint"], str(self.checkpoints[pair["group"]]))
            self.assertEqual(pair["config_path"],
                             str(self.checkpoints[pair["group"]].parent / "params/config.yaml"))
        self.assertEqual(result, self.build())

    def test_supermimic_membership_uses_absolute_paths_not_motion_names(self):
        result = self.build()
        pairs = {p["group"]: p for p in result["pairs"] if p["group"] in SOURCES}
        self.assertTrue(pairs["advanced_locomotion"]["supermimic_in_training"])
        self.assertFalse(pairs["dancing"]["supermimic_in_training"])
        evidence = result["supermimic_training_membership"]
        self.assertEqual(evidence["manifest_path"], str(self.manifest))
        self.assertEqual(evidence["count"], 3)
        self.assertFalse(evidence["checkpoint_bound"])
        self.assertEqual(evidence["membership_status"], "local_manifest_reconstructed_not_checkpoint_bound")

    def test_missing_supermimic_manifest_means_unknown_not_false(self):
        self.manifest.unlink()
        self.assertTrue(all(p["supermimic_in_training"] is None for p in self.build()["pairs"]))

    def test_derived_hardlinks_are_not_reevaluated_and_untrained_classes_are_reported(self):
        alias = self.data / "seed_by_class/locomotion/double_leg_jump_selected/npz/advanced_locomotion/npz/copy.npz"
        alias.parent.mkdir(parents=True)
        os.link(self.motions["advanced_locomotion"], alias)
        self.write(self.data / "seed_by_class/locomotion/baseline/npz/same_name.npz")
        self.write(self.data / "uneven/platform/step.npz")
        result = self.build()
        self.assertEqual(len(result["pairs"]), 44)
        self.assertEqual(result["total_npz_paths"], 50)
        unsupported = {r["relative_directory"]: r for r in result["unsupported"]}
        self.assertEqual(unsupported[str(alias.parent.relative_to(self.data))]["reason"],
                         "duplicate_of_paired_motion")
        self.assertEqual(unsupported["uneven/platform"]["count"], 1)
        self.assertEqual(unsupported["seed_by_class/locomotion/baseline/npz"]["count"], 1)

    def test_pick_place_and_directory_membership_are_explicitly_not_frozen_training_manifests(self):
        groups = {g["id"]: g for g in self.build()["groups"]}
        self.assertEqual(groups["pick_place"]["membership_status"], "historical_membership_unverified")
        self.assertEqual(groups["advanced_locomotion"]["membership_status"], "training_directory_reconstructed")
        self.assertEqual(groups["carry"]["membership_status"], "training_bundle_verified")

    def test_changed_baseline_checkpoint_is_rejected(self):
        self.checkpoints["carry"].write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "(?i)sha256|hash"):
            self.build()

    def test_conflicting_advanced_catalog_alias_is_rejected(self):
        catalog = json.loads(self.catalog_path.read_text())
        catalog["groups"]["advanced_dynamics"]["policies"]["non_wbo"]["checkpoint_sha256"] = "0" * 64
        self.catalog_path.write_text(json.dumps(catalog))
        with self.assertRaises(ValueError):
            self.build()

    def test_wrong_actor_abi_or_training_selector_is_rejected(self):
        config_path = self.checkpoints["dancing"].parent / "params/config.yaml"
        wrong_abi = json.loads(config_path.read_text())
        wrong_abi["actor_observations"] = {"bad": {"dim": 169}}
        for name, content in [("config.yaml", wrong_abi),
                              ("env.yaml", {"commands": {"motion": {"motion_file": "data/g1/untrained"}}})]:
            with self.subTest(name=name):
                path = self.checkpoints["dancing"].parent / "params" / name
                original = path.read_bytes()
                path.write_text(json.dumps(content))
                try:
                    with self.assertRaises(ValueError):
                        self.build()
                finally:
                    path.write_bytes(original)

    def test_bundle_cannot_assign_an_untrained_class_or_missing_file(self):
        unsupported = self.write(self.data / "seed_by_class/locomotion/baseline/npz/extra.npz")
        self.bundle("carry/carry.npz", [unsupported])
        with self.assertRaises(ValueError):
            self.build()
        self.bundle("carry/carry.npz", [self.motions["carry"].with_name("missing.npz")])
        with self.assertRaises(FileNotFoundError):
            self.build()

    def test_current_carry_files_outside_preserved_bundle_are_not_paired(self):
        extra = self.write(self.motions["carry"].with_name("not_in_training_bundle.npz"))
        result = self.build()
        self.assertNotIn(str(extra), {p["path"] for p in result["pairs"]})
        self.assertEqual(len(result["pairs"]), 44)
        self.assertEqual(sum(r["count"] for r in result["unsupported"]), 4)

    def test_wrong_supermimic_manifest_count_or_relative_path_is_rejected(self):
        self.training_manifest([self.motions["carry"]])
        with self.assertRaises(ValueError):
            self.build()
        self.training_manifest([Path("relative.npz"), self.lafan[0], self.lafan[1]])
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
