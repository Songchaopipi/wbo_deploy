"""Tensor-only tracking actor ABI and pinned export parity checks."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUPER_ROOT = ROOT.parents[1] / "supermimic_vibed"
SUPER_CKPT = SUPER_ROOT / "logs/from_a800/wbo_recovery/ckpt_012000.pt"
WIDTHS = dict(ref_base_height=1, ref_base_lin_vel_b=3, ref_base_ang_vel_b=3,
              ref_gravity_b=3, ref_joint_pos=29, ref_joint_vel=29,
              base_ang_vel=3, projected_gravity=3, joint_pos=29,
              joint_vel=29, actions=29)


def actors():
    return importlib.import_module("evaluation.compare_tracking.actors")


def baseline_files(directory, *, full=True, names=None):
    from scripts.prepare_motion_library import JOINT_NAMES

    names = names or [name for name in WIDTHS if full or name != "ref_joint_vel"]
    width = sum(WIDTHS[name] for name in names)
    config = dict(joint_names=list(JOINT_NAMES), default_joint_pos=[.1]*29,
                  action=dict(action_mode="reference_residual", scale=[.5]*29),
                  actor_observations={name: dict(dim=WIDTHS[name], scale=[1.]*WIDTHS[name], params={})
                                      for name in names},
                  tracking=dict(anchor_body_name="torso_link", actor_history_length=1,
                                actor_observation_names=names))
    weight = torch.zeros(29, width)
    weight[0, 0] = 1.
    bias = torch.zeros(29)
    bias[1] = 25.
    state = {"mlp.0.weight": weight, "mlp.0.bias": bias,
             "obs_normalizer._mean": torch.zeros(1, width),
             "obs_normalizer._std": torch.full((1, width), .1),
             "obs_normalizer._var": torch.full((1, width), .01),
             "obs_normalizer.count": torch.tensor(12, dtype=torch.int64),
             "distribution.std_param": torch.ones(29)}
    checkpoint, config_path = Path(directory)/"actor.pt", Path(directory)/"config.yaml"
    torch.save({"actor_state_dict": state}, checkpoint)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return checkpoint, config_path, config


def sample_states(batch=2):
    def state():
        return dict(q=torch.full((batch, 29), .4), dq=torch.full((batch, 29), .7),
                    p=torch.zeros(batch, 3), R=torch.eye(3).repeat(batch, 1, 1),
                    v=torch.zeros(batch, 3), w=torch.tensor([7., 8., 9.]).repeat(batch, 1),
                    body_p=torch.zeros(batch, 30, 3),
                    body_R=torch.eye(3).repeat(batch, 30, 1, 1),
                    body_v=torch.zeros(batch, 30, 3), body_w=torch.zeros(batch, 30, 3))
    actual, ref = state(), state()
    actual["R"][:] = torch.tensor([[1.,0.,0.], [0.,0.,-1.], [0.,1.,0.]])
    actual["body_w"][:] = 99.
    ref["q"][:] = .6
    ref["dq"][:] = .8
    ref["body_p"][:, 15, 2] = 1.4
    ref["body_R"][:, 15] = torch.tensor([[0.,-1.,0.], [1.,0.,0.], [0.,0.,1.]])
    ref["body_v"][:, 15] = torch.tensor([1.,2.,3.])
    ref["body_w"][:, 15] = torch.tensor([4.,5.,6.])
    return ref, actual, torch.full((batch, 29), .9)


class NonWboActorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def test_actor_module_is_available(self):
        self.assertIsNotNone(importlib.util.find_spec("evaluation.compare_tracking.actors"))

    def test_observation_frames_relative_joints_and_optional_reference_velocity(self):
        values = dict(ref_base_height=[1.4], ref_base_lin_vel_b=[2.,-1.,3.],
                      ref_base_ang_vel_b=[5.,-4.,6.], ref_gravity_b=[0.,0.,-1.],
                      ref_joint_pos=[.6]*29, ref_joint_vel=[.8]*29,
                      base_ang_vel=[7.,9.,-8.], projected_gravity=[0.,-1.,0.],
                      joint_pos=[.3]*29, joint_vel=[.7]*29, actions=[.9]*29)
        for full, width in ((True, 161), (False, 132)):
            with self.subTest(width=width):
                ck, config, doc = baseline_files(self.directory.name, full=full)
                actor = actors().NonWboActor(ck, config, "cpu")
                ref, actual, previous = sample_states()
                obs = actor.observation(ref, actual, previous)
                expected = torch.tensor([x for name in doc["actor_observations"] for x in values[name]])
                self.assertEqual(actor.input_dim, width)
                torch.testing.assert_close(obs, expected.repeat(2, 1))

    def test_exported_order_and_per_element_scales_are_used(self):
        names = ["actions", *[name for name in WIDTHS if name != "actions"]]
        ck, config, doc = baseline_files(self.directory.name, names=names)
        doc["actor_observations"]["actions"]["scale"] = list(range(1, 30))
        config.write_text(yaml.safe_dump(doc, sort_keys=False))
        actor = actors().NonWboActor(ck, config, "cpu")
        obs = actor.observation(*sample_states())
        torch.testing.assert_close(obs[:, :29], (.9*torch.arange(1,30)).repeat(2, 1))
        torch.testing.assert_close(obs[:, 29], torch.full((2,), 1.4))

    def test_normalization_epsilon_raw_actions_and_reference_residual_targets(self):
        ck, config, _ = baseline_files(self.directory.name)
        actor = actors().NonWboActor(ck, config, "cpu")
        obs = torch.zeros(3, 161)
        obs[:, 0] = .11
        action = actor.act(obs)
        torch.testing.assert_close(action[:, 0], torch.ones(3))
        torch.testing.assert_close(action[:, 1], torch.full((3,), 25.))
        target = actor.targets(action, torch.full((3,29), .6))
        torch.testing.assert_close(target[:, 0], torch.full((3,), 1.1))
        torch.testing.assert_close(target[:, 1], torch.full((3,), 13.1))

    def test_rejects_wrong_width_wbo_config_and_unknown_terms(self):
        for change in ("width", "wbo", "term"):
            with self.subTest(change=change):
                ck, config, doc = baseline_files(self.directory.name)
                if change == "width":
                    doc["actor_observations"]["actions"]["dim"] = 28
                elif change == "wbo":
                    doc["tracking"]["orientation_observation_mode"] = "wbo"
                else:
                    doc["actor_observations"]["unknown"] = dict(dim=1, scale=[1.])
                config.write_text(yaml.safe_dump(doc, sort_keys=False))
                with self.assertRaises(ValueError):
                    actors().NonWboActor(ck, config, "cpu")

    def test_pinned_non_wbo_exports_match_source_checkpoints(self):
        import onnxruntime as ort

        manifests = sorted((ROOT/"config/comparisons/rotation_tracking").glob("*/non_wbo/params/bundle_manifest.json"))
        if not manifests:
            self.skipTest("Pinned local baseline exports unavailable")
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text())
            ck = Path(manifest["source_checkpoint"])
            if not ck.is_file():
                self.skipTest(f"Pinned checkpoint unavailable: {ck}")
            with self.subTest(bundle=manifest_path.parents[2].name):
                actor = actors().NonWboActor(ck, manifest_path.with_name("config.yaml"), "cpu")
                state = torch.load(ck, map_location="cpu", weights_only=False)["actor_state_dict"]
                obs = state["obs_normalizer._mean"] + torch.tensor([[-1.],[0.],[1.]])*(state["obs_normalizer._std"]+.01)
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                session = ort.InferenceSession(str(manifest_path.with_name("policy.onnx")),
                                               sess_options=options, providers=["CPUExecutionProvider"])
                expected = np.concatenate([session.run(None, {"obs": row.numpy()})[0]
                                           for row in obs.split(1)])
                np.testing.assert_allclose(actor.act(obs).numpy(), expected, atol=2e-5, rtol=2e-5)

    def test_original_full_lafan_132_checkpoint_matches_its_tensor_equations(self):
        run = ROOT.parent/"wbc-mjlab/logs/rsl_rl/wbc_g1/2026-07-28_07-11-24"
        checkpoint = run/"model_20000.pt"
        if not checkpoint.is_file():
            self.skipTest("Original full LAFAN checkpoint unavailable")
        actor = actors().NonWboActor(checkpoint, run/"params/config.yaml", "cpu")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        obs = torch.linspace(-.2, .2, 132).repeat(2, 1)
        expected = (obs-state["obs_normalizer._mean"])/(state["obs_normalizer._std"]+.01)
        for i in range(5):
            expected = torch.nn.functional.linear(expected, state[f"mlp.{2*i}.weight"], state[f"mlp.{2*i}.bias"])
            if i < 4:
                expected = torch.nn.functional.elu(expected)
        self.assertEqual(actor.observation(*sample_states()).shape, (2,132))
        torch.testing.assert_close(actor.act(obs), expected)


class SuperWboActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SUPER_CKPT.is_file():
            raise unittest.SkipTest("Original local SuperMimic checkpoint unavailable")
        cls.actor = actors().SuperWboActor(SUPER_CKPT, "cpu")
        from supermimic.motion import MotionLib
        from supermimic.rotations import quat_to_mat

        with np.load(ROOT/"tests/fixtures/supermimic_feature_parity.npz", allow_pickle=False) as data:
            cls.golden = {key: data[key].copy() for key in data.files}
        g = cls.golden
        # The playback fixture also probes clamping outside the clip. Evaluation
        # supplies valid global frame indices, as required by the original MDP.
        valid = (g["frames"] >= 0) & (g["frames"] < len(g["motion_joint_pos"]))
        for key in ("frames", "snapshot_q", "snapshot_dq", "snapshot_quat", "snapshot_gyro",
                    "previous_action", "observations", "goals"):
            g[key] = g[key][valid]
        reference = MotionLib.__new__(MotionLib)
        reference.num_frames = len(g["motion_joint_pos"])
        reference.device = "cpu"
        reference.q = torch.tensor(g["motion_joint_pos"])
        reference.qd = torch.tensor(g["motion_joint_vel"])
        reference.root_R = quat_to_mat(torch.tensor(g["motion_body_quat_w"][:,0]))
        for name, source in (("root_p","pos"), ("root_v","lin_vel"), ("root_w","ang_vel")):
            setattr(reference, name, torch.tensor(g[f"motion_body_{source}_w"][:,0]))
        reference.root_v_local = (reference.root_R.transpose(-1,-2) @ reference.root_v[...,None]).squeeze(-1)
        reference.clip_id = torch.zeros(reference.num_frames, dtype=torch.long)
        reference.clip_start = torch.tensor([0])
        reference.clip_len = torch.tensor([reference.num_frames])
        reference.clip_end = reference.clip_len-1
        cls.actor.set_reference(reference)
        cls.reference = reference
        R = quat_to_mat(torch.tensor(g["snapshot_quat"]))
        cls.actual = dict(q=torch.tensor(g["snapshot_q"]), dq=torch.tensor(g["snapshot_dq"]),
                          p=torch.zeros(len(R),3), R=R, v=torch.zeros(len(R),3),
                          w=(R @ torch.tensor(g["snapshot_gyro"])[...,None]).squeeze(-1))
        cls.frames = torch.tensor(g["frames"], dtype=torch.long)
        cls.previous = torch.tensor(g["previous_action"])

    def test_features_match_original_wbo_golden_abi(self):
        obs, goal = self.actor.features(self.actual, self.frames, self.previous)
        np.testing.assert_allclose(obs.numpy(), self.golden["observations"], atol=3e-6, rtol=2e-6)
        np.testing.assert_allclose(goal.numpy(), self.golden["goals"], atol=3e-6, rtol=2e-6)

    def test_history_and_clamped_actor_match_pinned_onnx(self):
        import onnxruntime as ort

        action, history = self.actor.act(self.actual, self.frames, None, self.previous)
        obs, goal = self.actor.features(self.actual, self.frames, self.previous)
        torch.testing.assert_close(history, obs[:,None].repeat(1,10,1))
        onnx = ROOT/"config/policy/supermimic_wbo_recovery_12000/params/policy.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])
        for i in (0, 5, len(history)-1):
            expected = session.run(None, {"obs_history": history[i:i+1].numpy(), "goal":goal[i:i+1].numpy()})[0]
            np.testing.assert_allclose(action[i:i+1].numpy(), expected, atol=2e-5, rtol=2e-5)
        _, updated = self.actor.act(self.actual, self.frames, history, torch.zeros_like(self.previous))
        torch.testing.assert_close(updated[:,:-1], history[:,1:])
        self.assertTrue(bool((action.abs() <= 20).all()))
        torch.testing.assert_close(self.actor.targets(torch.ones(2,29)),
                                   (self.actor.default_q+self.actor.scale).repeat(2,1))

    def test_tracking_checkpoint_is_rejected_before_actor_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"tracking.pt"
            torch.save({"args":{"task":"tracking"}}, path)
            with self.assertRaises(ValueError):
                actors().SuperWboActor(path, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gpu_actor_moves_reference_and_matches_cpu_feature_contract(self):
        class DeviceReference(type(self.reference)):
            def future_frames(self, f, count):
                return torch.minimum(f[:, None]+torch.arange(1, count+1, device=self.device),
                                     self.clip_end[self.clip_id[f]][:, None])

        reference = DeviceReference.__new__(DeviceReference)
        reference.__dict__.update(self.reference.__dict__)
        actor = actors().SuperWboActor(SUPER_CKPT, "cuda:0")
        actor.set_reference(reference)
        obs, goal = actor.features(self.actual, self.frames, self.previous)
        np.testing.assert_allclose(obs.cpu().numpy(), self.golden["observations"], atol=5e-6, rtol=5e-6)
        np.testing.assert_allclose(goal.cpu().numpy(), self.golden["goals"], atol=5e-6, rtol=5e-6)
        action, history = actor.act(self.actual, self.frames, None, self.previous)
        self.assertEqual(action.device.type, "cuda")
        self.assertEqual(history.shape, (len(self.frames),10,99))
        self.assertEqual(self.reference.q.device.type, "cpu")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
