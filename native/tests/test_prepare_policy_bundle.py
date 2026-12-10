from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import yaml


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_policy_bundle.py"
SPEC = importlib.util.spec_from_file_location("prepare_policy_bundle", SCRIPT)
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


class PolicyBundleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def create_export(self, family="base", *, legacy_command=False, repeated_scales=False):
        run = self.root / family
        params = run / "params"
        params.mkdir(parents=True)
        layout = bundle.CORE_OBSERVATIONS
        if family == "wbo_tracking":
            layout += bundle.WBO_FEEDBACK
        names = [name for name, _ in layout]
        tracking = {
            "anchor_body_name": "torso_link", "has_state_estimation": False,
            "wbc_command_dim": 68, "actor_history_length": 1,
            "orientation_observation_mode": "base" if family == "base" else "wbo",
            "actor_observation_names": names, "reference_observation_names": bundle.REFERENCE_NAMES,
        }
        if family != "base":
            model_path = params / "wbo_model.npz"
            np.savez(model_path, Theta=np.zeros((3, 1540)), q_mean=np.zeros(19),
                     q_scale=np.ones(19), poly_degree=np.array([3]),
                     joint_names=np.array(bundle.WBO_JOINT_NAMES, dtype=object),
                     parameterization=np.array(["so3_exp"], dtype=object),
                     so3_jacobian=np.array(["left"], dtype=object))
            tracking.update(wbo_model_file="wbo_model.npz", wbo_joint_names=list(bundle.WBO_JOINT_NAMES),
                            wbo_polynomial_degree=3, wbo_so3_jacobian="left",
                            wbo_model_sha256=bundle.sha256(model_path))
        observations = {
            name: {"dim": width, "scale": [1.0] * width,
                   "params": {"command_name": "motion"} if name.startswith(("ref_", "wbo_")) else {}}
            for name, width in layout
        }
        doc = {
            "schema_version": bundle.SCHEMA, "robot_id": "g1", "policy_step_dt": 0.02,
            "joint_names": list(bundle.JOINT_NAMES), "default_joint_pos": [0.0] * 29,
            "stiffness": [40.0] * 29, "damping": [2.0] * 29,
            "action": {"action_mode": "reference_residual", "scale": [0.5] * 29,
                       "command_name": "motion"}, "tracking": tracking,
            "actor_observations": observations,
        }
        self.write_config(params, doc)
        width = sum(width for _, width in layout)
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["obs", "weights"], ["actions"])], "test_policy",
            [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, width])],
            [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 29])],
            [numpy_helper.from_array(np.zeros((width, 29), dtype=np.float32), "weights")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
        metadata = {
            "policy_only_export": "true", "action_mode": "reference_residual",
            "joint_names": ",".join(bundle.JOINT_NAMES),
            "observation_names": ",".join(names), "default_joint_pos": ",".join(["0.000"] * 29),
            "action_scale": ",".join(["0.500"] * (58 if repeated_scales else 29)),
            "command_names": "motion", "anchor_body_name": "torso_link",
            "wbc_command_dim": "39" if legacy_command else "68",
        }
        helper.set_model_props(model, metadata)
        onnx.save(model, params / "policy.onnx")
        return run, params, doc

    def write_config(self, params, doc):
        (params / "config.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    def test_all_three_contracts_validate_and_copy_without_source_changes(self):
        for family in ("base", "wbo_dynamics", "wbo_tracking"):
            with self.subTest(family=family):
                run, params, _ = self.create_export(family)
                source_hashes = {path.name: bundle.sha256(path) for path in params.iterdir()}
                output = self.root / f"{family}_bundle"
                report = bundle.prepare_bundle(run, output)
                self.assertEqual(report["family"], family)
                self.assertEqual(report["observation_dim"], 169 if family == "wbo_tracking" else 161)
                self.assertEqual(source_hashes, {path.name: bundle.sha256(path) for path in params.iterdir()})
                self.assertEqual(report["files"], json.loads((output / bundle.MANIFEST).read_text())["files"])
                shutil.rmtree(run)
                relocated = self.root / f"{family}_moved"
                output.rename(relocated)
                self.assertEqual(bundle.validate_bundle(relocated)[1]["family"], family)

    def test_corrupt_onnx_rejected(self):
        _, params, _ = self.create_export()
        (params / "policy.onnx").write_bytes(b"corrupt graph")
        with self.assertRaisesRegex(bundle.BundleError, "Invalid/corrupt ONNX"):
            bundle.validate_bundle(params)

    def test_obs_order_and_dimension_rejected(self):
        _, params, doc = self.create_export()
        changed = copy.deepcopy(doc)
        changed["tracking"]["actor_observation_names"][0:2] = reversed(
            changed["tracking"]["actor_observation_names"][0:2])
        self.write_config(params, changed)
        with self.assertRaisesRegex(bundle.BundleError, "names/order"):
            bundle.validate_bundle(params)
        changed = copy.deepcopy(doc)
        changed["actor_observations"]["ref_joint_vel"]["dim"] = 28
        self.write_config(params, changed)
        with self.assertRaisesRegex(bundle.BundleError, "ref_joint_vel.dim"):
            bundle.validate_bundle(params)

    def test_onnx_shape_rejected(self):
        _, params, _ = self.create_export()
        model = onnx.load(params / "policy.onnx")
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
        model.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 2
        onnx.save(model, params / "policy.onnx")
        with self.assertRaisesRegex(bundle.BundleError, "shape must be static"):
            bundle.validate_bundle(params)

    def test_missing_wbo_artifact_rejected(self):
        _, params, _ = self.create_export("wbo_tracking")
        (params / "wbo_model.npz").unlink()
        with self.assertRaisesRegex(bundle.BundleError, "Missing exported WBO artifact"):
            bundle.validate_bundle(params)

    def test_wbo_hash_mismatch_rejected(self):
        _, params, _ = self.create_export("wbo_dynamics")
        with (params / "wbo_model.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(bundle.BundleError, "SHA256 mismatch"):
            bundle.validate_bundle(params)

    def test_nested_wbo_artifact_is_copied_with_relative_bundle_path(self):
        _, params, doc = self.create_export("wbo_tracking")
        (params / "assets").mkdir()
        (params / "wbo_model.npz").rename(params / "assets" / "trained_model.npz")
        doc["tracking"]["wbo_model_file"] = "assets/trained_model.npz"
        self.write_config(params, doc)
        output = self.root / "nested_bundle"
        report = bundle.prepare_bundle(params, output)
        self.assertEqual(yaml.safe_load((output / "config.yaml").read_text())["tracking"]["wbo_model_file"],
                         "wbo_model.npz")
        self.assertNotEqual(report["source_files"]["config.yaml"], report["files"]["config.yaml"])
        shutil.rmtree(params)
        self.assertEqual(bundle.validate_bundle(output)[1]["family"], "wbo_tracking")

    def test_object_metadata_rejects_arbitrary_pickle_function(self):
        class InvalidObject:
            def __reduce__(self):
                return print, ("must never execute",)

        path = self.root / "invalid_metadata.npz"
        np.savez(path, joint_names=np.array([InvalidObject()], dtype=object))
        with self.assertRaisesRegex(bundle.BundleError, "Disallowed pickle object"):
            bundle.npz_strings(path, "joint_names")

    def test_history_and_gain_nan_rejected(self):
        _, params, doc = self.create_export()
        changed = copy.deepcopy(doc)
        changed["tracking"]["actor_history_length"] = 8
        self.write_config(params, changed)
        with self.assertRaisesRegex(bundle.BundleError, "actor_history_length"):
            bundle.validate_bundle(params)
        changed = copy.deepcopy(doc)
        changed["stiffness"][0] = float("nan")
        self.write_config(params, changed)
        with self.assertRaisesRegex(bundle.BundleError, "stiffness contains NaN"):
            bundle.validate_bundle(params)

    def test_joint_order_mismatch_rejected(self):
        _, params, doc = self.create_export()
        doc["joint_names"][0], doc["joint_names"][1] = doc["joint_names"][1], doc["joint_names"][0]
        self.write_config(params, doc)
        with self.assertRaisesRegex(bundle.BundleError, "joint_names order"):
            bundle.validate_bundle(params)

    def test_existing_output_is_never_overwritten(self):
        _, params, _ = self.create_export()
        output = self.root / "existing"
        output.mkdir()
        marker = output / "marker"
        marker.write_text("preserve")
        with self.assertRaisesRegex(bundle.BundleError, "will not be overwritten"):
            bundle.prepare_bundle(params, output)
        self.assertEqual(marker.read_text(), "preserve")

    def test_bundle_integrity_manifest_detects_changed_gains(self):
        _, params, _ = self.create_export()
        output = self.root / "prepared"
        bundle.prepare_bundle(params, output)
        doc = yaml.safe_load((output / "config.yaml").read_text())
        doc["stiffness"][0] += 1.0
        self.write_config(output, doc)
        with self.assertRaisesRegex(bundle.BundleError, "integrity check failed"):
            bundle.validate_bundle(output)

    def test_legacy_command_dim_requires_explicit_opt_in(self):
        _, params, _ = self.create_export(legacy_command=True, repeated_scales=True)
        with self.assertRaisesRegex(bundle.BundleError, "allow-legacy-command-dim"):
            bundle.validate_bundle(params)
        report = bundle.validate_bundle(params, allow_legacy_command_dim=True)[1]
        self.assertEqual(len(report["warnings"]), 2)

    def test_nonidentical_repeated_scale_rows_rejected(self):
        _, params, _ = self.create_export(repeated_scales=True)
        model = onnx.load(params / "policy.onnx")
        for entry in model.metadata_props:
            if entry.key == "action_scale":
                entry.value = ",".join(["0.500"] * 57 + ["0.600"])
        onnx.save(model, params / "policy.onnx")
        with self.assertRaisesRegex(bundle.BundleError, "nonidentical"):
            bundle.validate_bundle(params)

    def test_missing_policy_does_not_guess_checkpoint(self):
        _, params, _ = self.create_export()
        (params / "policy.onnx").unlink()
        (params.parent / "model_999.pt").write_bytes(b"not an export")
        with self.assertRaisesRegex(bundle.BundleError, "will not be guessed"):
            bundle.validate_bundle(params)

    def test_missing_onnx_dependency_is_an_error(self):
        _, params, _ = self.create_export()
        original_import = __import__

        def import_without_onnx(name, *args, **kwargs):
            if name == "onnx":
                raise ImportError("test absent dependency")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=import_without_onnx):
            with self.assertRaisesRegex(bundle.BundleError, "No checks were skipped"):
                bundle.validate_bundle(params)

    def test_check_only_cli_is_read_only(self):
        run, params, _ = self.create_export()
        before = sorted(str(path.relative_to(run)) for path in run.rglob("*"))
        result = subprocess.run([sys.executable, str(SCRIPT), "--source", str(run), "--check-only"],
                                capture_output=True, text=True, check=False, cwd="/")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["observation_dim"], 161)
        self.assertEqual(before, sorted(str(path.relative_to(run)) for path in run.rglob("*")))
        self.assertFalse((params / bundle.MANIFEST).exists())


if __name__ == "__main__":
    unittest.main()
