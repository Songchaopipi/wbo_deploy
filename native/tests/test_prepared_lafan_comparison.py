from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation/compare_tracking"), str(ROOT / "scripts"),
                str(ROOT.parents[1] / "supermimic_vibed")]


def test_prepared_reference_keeps_original_frames_and_velocities():
    from reference import PreparedReference
    path = ROOT / "config/clips/instanttrack_lafan_rotation/dance2_subject1.npz"
    reference = PreparedReference([path], "cpu")
    with np.load(path, allow_pickle=False) as raw:
        assert reference.num_frames == len(raw["joint_pos"])
        np.testing.assert_array_equal(reference.q.numpy(), raw["joint_pos"])
        np.testing.assert_array_equal(reference.qd.numpy(), raw["joint_vel"])
        np.testing.assert_array_equal(reference.body_p.numpy(), raw["body_pos_w"])
    last = torch.tensor([reference.num_frames-1])
    assert reference.future_frames(last, 10).tolist() == [[reference.num_frames-1]*10]
    assert reference.frame(last)["body_R"].shape == (1, 30, 3, 3)


def test_cpu_common_plant_uses_same_model_and_independent_worlds():
    import json
    from physics import CpuCommonPlant
    from prepare_motion_library import BODY_NAMES
    bundle = ROOT / "config/policy/instanttrack_wbo_49544_lafan"
    cfg = json.loads((bundle / "params/config.json").read_text())
    with np.load(ROOT / "config/clips/instanttrack_lafan_rotation/dance2_subject1.npz") as raw:
        nominal_q = raw["joint_pos"][0]
        nominal_p = raw["body_pos_w"][0, 0]
    plant = CpuCommonPlant(bundle / "robot/scene.xml", cfg["joint_names"], BODY_NAMES,
                           cfg["stiffness"], cfg["damping"], cfg["effort_limit"], nominal_q, nominal_p, 2)
    before = plant.refresh()
    target = torch.tensor(nominal_q).repeat(2, 1)
    after = plant.step(target)
    torch.testing.assert_close(after["q"][0], after["q"][1], atol=0, rtol=0)
    assert bool(torch.isfinite(after["body_p"]).all())
    assert not torch.equal(before["q"], after["q"])


def test_physical_evaluation_records_limb_error_without_calling_it_a_fall():
    from run_prepared_lafan import terminal_failure
    values = torch.zeros(1, 10)
    values[0, 7] = .26
    R = torch.eye(3).unsqueeze(0)
    invalid = torch.tensor([False])
    assert bool(terminal_failure(values, R, R, invalid, "tracking")[0])
    assert not bool(terminal_failure(values, R, R, invalid, "physical")[0])
    values[0, 6] = .26
    assert bool(terminal_failure(values, R, R, invalid, "physical")[0])
