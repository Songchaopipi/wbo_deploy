from __future__ import annotations

import hashlib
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
import onnxruntime as ort
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "checkpoint_export.py"
TRAINING = ROOT.parent / "wbc-mjlab"
PINNED_WBO = TRAINING / "src/wbc_mjlab/wbo/assets/g1_wbo_so3_19d_deg3.npz"
PICK_PLACE = TRAINING / "logs/rsl_rl/pick_place_wbo_dynamics/2026-08-06_23-55-43/model_19999.pt"
WBO_BINDINGS = {
    "ref_base_ang_vel_b": "wbc_mjlab.wbo.terms.ref_wbo_ang_vel",
    "ref_gravity_b": "wbc_mjlab.wbo.terms.ref_wbo_projected_gravity",
    "base_ang_vel": "wbc_mjlab.wbo.terms.wbo_ang_vel",
    "projected_gravity": "wbc_mjlab.wbo.terms.wbo_projected_gravity",
}
BUNDLE_SPEC = importlib.util.spec_from_file_location(
    "test_checkpoint_bundle_validator", ROOT / "scripts" / "prepare_policy_bundle.py")
bundle = importlib.util.module_from_spec(BUNDLE_SPEC)
BUNDLE_SPEC.loader.exec_module(bundle)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CheckpointExportTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "Exact-checkpoint export helper is not implemented")
        spec = importlib.util.spec_from_file_location("checkpoint_export_under_test", SCRIPT)
        self.export = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.export)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, family="base"):
        run = self.root / family
        params = run / "params"
        params.mkdir(parents=True)
        layout = bundle.CORE_OBSERVATIONS
        if family == "wbo_tracking":
            layout += bundle.WBO_FEEDBACK
        names = [name for name, _ in layout]
        width = sum(dim for _, dim in layout)
        tracking = {
            "anchor_body_name": "torso_link", "has_state_estimation": False,
            "wbc_command_dim": 68, "actor_history_length": 1,
            "orientation_observation_mode": "base" if family == "base" else "wbo",
            "actor_observation_names": names,
            "reference_observation_names": bundle.REFERENCE_NAMES,
        }
        if family != "base":
            (params / "assets").mkdir()
            artifact = params / "assets" / "trained_wbo.npz"
            np.savez(artifact, Theta=np.zeros((3, 1540)), q_mean=np.zeros(19),
                     q_scale=np.ones(19), poly_degree=np.array([3]),
                     joint_names=np.array(bundle.WBO_JOINT_NAMES),
                     parameterization=np.array(["so3_exp"]), so3_jacobian=np.array(["left"]))
            tracking.update(wbo_model_file="assets/trained_wbo.npz",
                            wbo_joint_names=list(bundle.WBO_JOINT_NAMES),
                            wbo_polynomial_degree=3, wbo_so3_jacobian="left",
                            wbo_model_sha256=digest(artifact))
        config = {
            "schema_version": "wbc_tracking_params_v1", "robot_id": "g1",
            "policy_step_dt": 0.02, "joint_names": list(bundle.JOINT_NAMES),
            "default_joint_pos": [0.1] * 29, "stiffness": [40.0] * 29,
            "damping": [2.0] * 29,
            "action": {"action_mode": "reference_residual", "scale": [0.5] * 29,
                       "command_name": "motion"}, "tracking": tracking,
            "actor_observations": {
                name: {"dim": dim, "scale": [1.0] * dim,
                       "params": {"command_name": "motion"}
                       if name.startswith(("ref_", "wbo_")) else {}}
                for name, dim in layout},
        }
        (params / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        # Tuple tags are emitted by the real training configuration serializer.
        agent = {"obs_groups": {"actor": ("actor",), "critic": ("critic",)},
                 "clip_actions": None,
                 "actor": {"class_name": "MLPModel", "hidden_dims": (16, 12, 8, 6),
                           "activation": "elu", "obs_normalization": True,
                           "cnn_cfg": None, "rnn_type": None,
                           "rnn_hidden_dim": 256, "rnn_num_layers": 1,
                           "distribution_cfg": {"class_name": "GaussianDistribution",
                                                "std_type": "scalar", "init_std": 1.0}}}
        (params / "agent.yaml").write_text(yaml.dump(agent, sort_keys=False))
        rng = np.random.default_rng(123)
        state = {}
        dims = [width, 16, 12, 8, 6, 29]
        for i, (incoming, outgoing) in enumerate(zip(dims, dims[1:])):
            state[f"mlp.{2 * i}.weight"] = torch.from_numpy(
                rng.normal(0, 0.15, (outgoing, incoming)).astype(np.float32))
            state[f"mlp.{2 * i}.bias"] = torch.from_numpy(
                rng.normal(0, 0.1, outgoing).astype(np.float32))
        state["obs_normalizer._mean"] = torch.linspace(-3, 4, width).reshape(1, width)
        state["obs_normalizer._std"] = torch.linspace(0, 2, width).reshape(1, width)
        state["obs_normalizer._var"] = state["obs_normalizer._std"].square()
        state["obs_normalizer.count"] = torch.tensor(123456, dtype=torch.int64)
        state["distribution.std_param"] = torch.ones(29)
        checkpoint = run / "model_17000.pt"
        # Iteration deliberately differs from the filename: filenames are not evidence.
        torch.save({"actor_state_dict": state, "iter": 71}, checkpoint)
        # A stale (even corrupt) params/policy.onnx must never be the exported policy.
        (params / "policy.onnx").write_bytes(b"unrelated stale export")
        return checkpoint, params, state

    def reference(self, raw, state):
        x = (raw - state["obs_normalizer._mean"].numpy()) / (
            state["obs_normalizer._std"].numpy() + np.float32(0.01))
        for index in (0, 2, 4, 6, 8):
            x = x @ state[f"mlp.{index}.weight"].numpy().T + state[f"mlp.{index}.bias"].numpy()
            if index != 8:
                x = np.where(x >= 0, x, np.expm1(np.minimum(x, 0)))
        return x

    def legacy_fixture(self):
        checkpoint, params, state = self.fixture()
        config = yaml.safe_load((params / "config.yaml").read_text())
        del config["tracking"]["orientation_observation_mode"]
        (params / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        env = {"observations": {"actor": {"terms": {
            name: {"func": func, "params": {"theta_path": str(PINNED_WBO.resolve())}}
            for name, func in WBO_BINDINGS.items()}}}}
        (params / "env.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
        return checkpoint, params, state, config, env

    @unittest.skipUnless(PINNED_WBO.is_file(), "Pinned local training artifact unavailable")
    def test_legacy_wbo_restored_only_from_saved_actor_bindings_with_provenance(self):
        checkpoint, params, _, original, _ = self.legacy_fixture()
        marker = self.root / "must_not_execute"
        env_path = params / "env.yaml"
        # Real env YAML contains Python slices/tuples; unrelated tags must stay inert.
        with env_path.open("a") as stream:
            stream.write("ignored_slice: !!python/object/apply:builtins.slice [null, null, null]\n"
                         "ignored_tuple: !!python/tuple [1, 2]\n"
                         f'ignored_call: !!python/object/apply:os.system ["touch {marker}"]\n')
        files = [checkpoint, *[p for p in params.rglob("*") if p.is_file()], PINNED_WBO]
        before = {str(p): digest(p) for p in files}
        output = self.root / "legacy_restored"
        report = self.export.prepare_checkpoint_bundle(checkpoint, output)
        self.assertFalse(marker.exists())
        self.assertEqual((report["family"], report["observation_dim"]), ("wbo_dynamics", 161))
        corrected = yaml.safe_load((output / "config.yaml").read_text())
        self.assertEqual(corrected["actor_observations"], original["actor_observations"])
        self.assertEqual(corrected["tracking"]["orientation_observation_mode"], "wbo")
        self.assertEqual(corrected["tracking"]["wbo_model_sha256"], bundle.WBO_SHA256)
        self.assertEqual(corrected["tracking"]["wbo_joint_names"], list(bundle.WBO_JOINT_NAMES))
        self.assertEqual(corrected["tracking"]["wbo_polynomial_degree"], 3)
        self.assertEqual(corrected["tracking"]["wbo_so3_jacobian"], "left")
        self.assertEqual(digest(output / "wbo_model.npz"), bundle.WBO_SHA256)
        provenance = report["checkpoint_export"]
        self.assertEqual(provenance["source_files"]["env.yaml"]["sha256"], digest(env_path))
        self.assertEqual(provenance["source_files"]["wbo_model.npz"]["sha256"], bundle.WBO_SHA256)
        correction, = provenance["metadata_corrections"]
        self.assertEqual(correction["tracking_updates"]["orientation_observation_mode"], "wbo")
        self.assertEqual(correction["source_config_sha256"], digest(params / "config.yaml"))
        self.assertEqual(correction["corrected_config_sha256"], digest(output / "config.yaml"))
        self.assertEqual({name: value["func"] for name, value in correction["actor_bindings"].items()}, WBO_BINDINGS)
        metadata = {p.key: p.value for p in onnx.load(output / "policy.onnx").metadata_props}
        self.assertEqual((metadata["orientation_observation_mode"], metadata["wbc_command_dim"]), ("wbo", "68"))
        self.assertEqual(before, {str(p): digest(p) for p in files})
        shutil.rmtree(checkpoint.parent)
        self.assertEqual(bundle.validate_bundle(output)[1]["family"], "wbo_dynamics")

    def test_legacy_partial_bindings_inconsistent_paths_and_explicit_mode_rejected(self):
        checkpoint, params, _, config, env = self.legacy_fixture()
        original = yaml.safe_dump(env, sort_keys=False)
        changes = [
            lambda e: e["observations"]["actor"]["terms"].pop("projected_gravity"),
            lambda e: e["observations"]["actor"]["terms"]["base_ang_vel"].update(func="base_sensor"),
            lambda e: e["observations"]["actor"]["terms"]["base_ang_vel"].update(func="wbc_mjlab.wbo.terms.unknown"),
            lambda e: e["observations"]["actor"]["terms"]["base_ang_vel"]["params"].pop("theta_path"),
            lambda e: e["observations"]["actor"]["terms"]["base_ang_vel"]["params"].update(theta_path="/other/model.npz"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                altered = yaml.safe_load(original)
                change(altered)
                (params / "env.yaml").write_text(yaml.safe_dump(altered, sort_keys=False))
                output = self.root / f"legacy_invalid_{index}"
                with self.assertRaisesRegex(ValueError, "WBO|theta_path"):
                    self.export.prepare_checkpoint_bundle(checkpoint, output)
                self.assertFalse(output.exists())
        (params / "env.yaml").write_text(original)
        for mode in ("base", None):
            with self.subTest(mode=mode):
                config["tracking"]["orientation_observation_mode"] = mode
                (params / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
                output = self.root / "explicit_contradiction"
                with self.assertRaisesRegex(ValueError, "contradict"):
                    self.export.prepare_checkpoint_bundle(checkpoint, output)
                self.assertFalse(output.exists())

    def test_legacy_unpinned_or_missing_artifact_rejected(self):
        checkpoint, params, _, _, env = self.legacy_fixture()
        artifact = self.root / "unverified.npz"
        artifact.write_bytes(b"not the pinned WBO model")
        for target, message in ((artifact, "SHA256"), (self.root / "absent.npz", "Missing.*WBO")):
            with self.subTest(target=target):
                for term in env["observations"]["actor"]["terms"].values():
                    term["params"]["theta_path"] = str(target)
                (params / "env.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
                with self.assertRaisesRegex(ValueError, message):
                    self.export.prepare_checkpoint_bundle(checkpoint, self.root / "unpinned")
                self.assertFalse((self.root / "unpinned").exists())

    def test_legacy_critic_only_evidence_and_task_label_do_not_restore_actor(self):
        checkpoint, params, _, _, env = self.legacy_fixture()
        env["observations"]["critic"] = env["observations"].pop("actor")
        env["observations"]["actor"] = {"terms": {
            name: {"func": "base_sensor", "params": {}} for name in WBO_BINDINGS}}
        (params / "env.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
        renamed = self.root / "wbo_dynamics_task_label_is_not_evidence"
        checkpoint.parent.rename(renamed)
        report = self.export.prepare_checkpoint_bundle(renamed / checkpoint.name, self.root / "still_base")
        self.assertEqual(report["family"], "base")
        self.assertFalse((self.root / "still_base" / "wbo_model.npz").exists())

    @unittest.skipUnless(PICK_PLACE.is_file() and PINNED_WBO.is_file(), "Local pick-place checkpoint unavailable")
    def test_actual_pick_place_19999_is_wbo_dynamics_and_sources_unchanged(self):
        params = PICK_PLACE.parent / "params"
        files = [PICK_PLACE, PINNED_WBO, *[p for p in params.rglob("*") if p.is_file()]]
        before = {str(p): digest(p) for p in files}
        output = self.root / "actual_pick_place"
        report = self.export.prepare_checkpoint_bundle(PICK_PLACE, output)
        self.assertEqual((report["family"], report["observation_dim"]), ("wbo_dynamics", 161))
        self.assertEqual(bundle.validate_bundle(output)[1]["orientation_observation_mode"], "wbo")
        self.assertEqual(report["checkpoint_export"]["checkpoint_iteration"], 19999)
        self.assertEqual(report["checkpoint_export"]["parity"]["passed"], True)
        self.assertEqual(before, {str(p): digest(p) for p in files})

    def test_exact_actor_normalizer_metadata_and_standalone_all_families(self):
        for family, width, mode in (("base", 161, "base"), ("wbo_dynamics", 161, "wbo"),
                                    ("wbo_tracking", 169, "wbo")):
            with self.subTest(family=family):
                checkpoint, params, state = self.fixture(family)
                before = {str(p.relative_to(checkpoint.parent)): digest(p)
                          for p in checkpoint.parent.rglob("*") if p.is_file()}
                output = self.root / (family + "_bundle")
                report = self.export.prepare_checkpoint_bundle(checkpoint, output)
                provenance = json.loads((output / "checkpoint_export.json").read_text())
                self.assertEqual(provenance["source_checkpoint_sha256"], digest(checkpoint))
                self.assertEqual(provenance["source_checkpoint"], str(checkpoint.resolve()))
                self.assertEqual(provenance["checkpoint_iteration"], 71)
                self.assertEqual(provenance["parity"]["passed"], True)
                self.assertGreaterEqual(provenance["parity"]["probe_count"], 16)
                self.assertLess(provenance["parity"]["max_abs_error"], 0.0001)
                self.assertEqual(report["checkpoint_export"], provenance)
                saved = json.loads((output / "bundle_manifest.json").read_text())
                self.assertEqual(saved["checkpoint_export_sha256"], digest(output / "checkpoint_export.json"))
                self.assertEqual(saved["checkpoint_export"], provenance)
                metadata = {p.key: p.value for p in onnx.load(output / "policy.onnx").metadata_props}
                self.assertEqual(metadata["source_checkpoint_sha256"], digest(checkpoint))
                self.assertEqual(metadata["source_checkpoint"], str(checkpoint.resolve()))
                self.assertEqual(metadata["wbc_command_dim"], "68")
                self.assertEqual(metadata["actor_history_length"], "1")
                self.assertEqual(metadata["orientation_observation_mode"], mode)
                session = ort.InferenceSession(str(output / "policy.onnx"), providers=["CPUExecutionProvider"])
                raw = (state["obs_normalizer._mean"] + 0.2 * state["obs_normalizer._std"]).numpy()
                np.testing.assert_allclose(session.run(None, {"obs": raw})[0],
                                           self.reference(raw, state), rtol=1e-5, atol=1e-6)
                self.assertEqual(before, {str(p.relative_to(checkpoint.parent)): digest(p)
                                          for p in checkpoint.parent.rglob("*") if p.is_file()})
                shutil.rmtree(checkpoint.parent)
                checked = bundle.validate_bundle(output)[1]
                self.assertEqual((checked["family"], checked["observation_dim"]), (family, width))
                self.assertEqual(set(p.name for p in output.iterdir()),
                                 {"policy.onnx", "config.yaml", "bundle_manifest.json", "checkpoint_export.json"}
                                 | ({"wbo_model.npz"} if mode == "wbo" else set()))

    def test_missing_actor_normalizer_unknown_weights_and_nonfinite_rejected(self):
        checkpoint, _, state = self.fixture()
        cases = [({k: v for k, v in state.items() if k != "obs_normalizer._std"}, "normalizer"),
                 (dict(state, **{"mlp.10.bias": torch.zeros(29)}), "state|architecture|keys"),
                 (dict(state, **{"mlp.0.weight": state["mlp.0.weight"].double()}), "float32"),
                 (dict(state, **{"obs_normalizer._std": torch.full((1, 161), float("nan"))}), "finite|NaN")]
        for index, (changed, message) in enumerate(cases):
            with self.subTest(index=index):
                torch.save({"actor_state_dict": changed}, checkpoint)
                output = self.root / f"invalid_{index}"
                with self.assertRaisesRegex(ValueError, message):
                    self.export.prepare_checkpoint_bundle(checkpoint, output)
                self.assertFalse(output.exists())
        torch.save({"model_state_dict": state}, checkpoint)
        with self.assertRaisesRegex(ValueError, "actor_state_dict"):
            self.export.prepare_checkpoint_bundle(checkpoint, self.root / "not_actor")

    def test_architecture_requires_agent_declaration_not_shape_guessing(self):
        checkpoint, params, _ = self.fixture()
        path = params / "agent.yaml"
        original = path.read_text()
        for before, after in (("- 16", "- 17"), ("activation: elu", "activation: made_up"),
                              ("class_name: MLPModel", "class_name: RNNModel"),
                              ("obs_normalization: true", "obs_normalization: false")):
            with self.subTest(after=after):
                path.write_text(original.replace(before, after))
                with self.assertRaises(ValueError):
                    self.export.prepare_checkpoint_bundle(checkpoint, self.root / "bad_arch")
                self.assertFalse((self.root / "bad_arch").exists())
        path.unlink()
        with self.assertRaisesRegex(ValueError, "agent.yaml"):
            self.export.prepare_checkpoint_bundle(checkpoint, self.root / "missing_agent")

    def test_existing_output_and_dangling_symlink_never_overwritten(self):
        checkpoint, _, _ = self.fixture()
        output = self.root / "existing"
        output.mkdir()
        (output / "marker").write_text("preserve")
        with self.assertRaisesRegex(ValueError, "overwrit"):
            self.export.prepare_checkpoint_bundle(checkpoint, output)
        self.assertEqual((output / "marker").read_text(), "preserve")
        link = self.root / "dangling"
        link.symlink_to(self.root / "absent")
        with self.assertRaisesRegex(ValueError, "overwrit"):
            self.export.prepare_checkpoint_bundle(checkpoint, link)
        self.assertTrue(link.is_symlink())

    def test_no_existing_onnx_needed_and_missing_dependency_is_actionable(self):
        checkpoint, params, _ = self.fixture()
        (params / "policy.onnx").unlink()
        self.export.prepare_checkpoint_bundle(checkpoint, self.root / "without_old_onnx")
        original = __import__

        def absent(name, *args, **kwargs):
            if name == "onnxruntime":
                raise ImportError("absent test dependency")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=absent):
            with self.assertRaisesRegex(ValueError, "onnxruntime.*g1_cp|g1_cp.*onnxruntime"):
                self.export.prepare_checkpoint_bundle(checkpoint, self.root / "missing_dep")
        self.assertFalse((self.root / "missing_dep").exists())

    def test_validated_mlp_fallback_when_rsl_rl_is_unavailable(self):
        checkpoint, _, state = self.fixture()
        original = __import__

        def absent(name, *args, **kwargs):
            if name.startswith("rsl_rl"):
                raise ImportError("absent optional rsl_rl")
            return original(name, *args, **kwargs)

        output = self.root / "fallback"
        with mock.patch("builtins.__import__", side_effect=absent):
            report = self.export.prepare_checkpoint_bundle(checkpoint, output)
        self.assertEqual(report["checkpoint_export"]["export_backend"], "validated_mlp")
        raw = state["obs_normalizer._mean"].numpy() + 0.1
        session = ort.InferenceSession(str(output / "policy.onnx"), providers=["CPUExecutionProvider"])
        np.testing.assert_allclose(session.run(None, {"obs": raw})[0], self.reference(raw, state),
                                   rtol=1e-5, atol=1e-6)

    def test_parity_failure_does_not_publish_bundle(self):
        checkpoint, _, _ = self.fixture()
        original = torch.onnx.export

        def corrupt(*args, **kwargs):
            original(*args, **kwargs)
            path = Path(args[2])
            model = onnx.load(path)
            bias = next(t for t in model.graph.initializer if t.name == "mlp.8.bias")
            value = onnx.numpy_helper.to_array(bias).copy() + 2
            bias.CopyFrom(onnx.numpy_helper.from_array(value, bias.name))
            onnx.save(model, path)

        output = self.root / "failed_parity"
        with mock.patch.object(torch.onnx, "export", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "parity"):
                self.export.prepare_checkpoint_bundle(checkpoint, output)
        self.assertFalse(output.exists())

    def test_validator_rejects_config_mismatch_and_corrupt_wbo(self):
        checkpoint, params, _ = self.fixture("wbo_tracking")
        artifact = params / "assets" / "trained_wbo.npz"
        original = artifact.read_bytes()
        artifact.write_bytes(original + b"tamper")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.export.prepare_checkpoint_bundle(checkpoint, self.root / "bad_wbo")
        self.assertFalse((self.root / "bad_wbo").exists())
        artifact.write_bytes(original)
        path = params / "config.yaml"
        path.write_text(path.read_text().replace("policy_step_dt: 0.02", "policy_step_dt: 0.01"))
        with self.assertRaisesRegex(ValueError, "policy_step_dt"):
            self.export.prepare_checkpoint_bundle(checkpoint, self.root / "bad_config")
        self.assertFalse((self.root / "bad_config").exists())

    def test_cli_from_unrelated_working_directory(self):
        checkpoint, _, _ = self.fixture()
        output = self.root / "cli"
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--checkpoint", str(checkpoint),
                                 "--output", str(output)], cwd="/", text=True,
                                capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["checkpoint_export"]["source_checkpoint_sha256"],
                         digest(checkpoint))
        again = subprocess.run([sys.executable, "-B", str(SCRIPT), "--checkpoint", str(checkpoint),
                                "--output", str(output)], cwd="/", text=True,
                               capture_output=True, check=False)
        self.assertEqual(again.returncode, 2)
        self.assertIn("overwrit", again.stderr)


if __name__ == "__main__":
    unittest.main()
