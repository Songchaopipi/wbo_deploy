from pathlib import Path
import importlib.util
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_five_cases_use_the_original_matching_baselines():
    from evaluation.compare_tracking.run_hard_five import select_cases
    records = select_cases()
    assert len(records) == 5
    assert len({r["motion_name"] for r in records}) == 5
    assert [Path(r["checkpoint"]).name for r in records] == ["model_26000.pt", "model_26000.pt", "model_19999.pt", "model_19999.pt", "model_20999.pt"]
    assert [r["catalog_rank"] for r in records] == [1, 2, 1, 2, 1]


def test_new_actor_features_match_the_exported_original_torch_fixture():
    from evaluation.compare_tracking.actors import InstantTrackActor
    bundle = ROOT / "config/policy/instanttrack_wbo"
    import json
    metadata = json.loads((bundle / "params/config.json").read_text())
    if not Path(metadata["source_checkpoint"]).is_file():
        pytest.skip("Local training checkpoint is unavailable")
    actor = InstantTrackActor(Path(metadata["source_checkpoint"]), "cpu")
    from instanttrack.motion import MotionLib
    motion = MotionLib([metadata["source_motion"]], actor.kin, "cpu", actor.robot.load_motion)
    actor.set_reference(motion)
    with np.load(bundle / "params/feature_parity.npz", allow_pickle=False) as data:
        q = torch.from_numpy(data["snapshot_q"])
        from instanttrack.rotations import quat_to_mat
        R = quat_to_mat(torch.from_numpy(data["snapshot_quat"]))
        gyro = torch.from_numpy(data["snapshot_gyro"])
        actual = dict(p=torch.zeros(len(q), 3), v=torch.zeros(len(q), 3), R=R,
                      w=(R @ gyro[..., None]).squeeze(-1), q=q, dq=torch.from_numpy(data["snapshot_dq"]))
        obs, goal = actor.features(actual, torch.from_numpy(data["frames"]), torch.zeros_like(q))
        np.testing.assert_allclose(obs.cpu().numpy(), data["observations"], atol=4e-6, rtol=2e-6)
        np.testing.assert_allclose(goal.cpu().numpy(), data["goals"], atol=4e-6, rtol=2e-6)
        action, history = actor.act(actual, torch.from_numpy(data["frames"]), None, torch.zeros_like(q))
        assert action.shape == (len(q), 29) and history.shape == (len(q), 10, 99)
        assert bool(torch.isfinite(action).all()) and float(action.abs().max()) <= 20.
