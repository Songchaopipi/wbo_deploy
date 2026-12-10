import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_motion_library import BODY_NAMES, JOINT_NAMES


def nominal_motion(tmp_path):
    defaults = yaml.safe_load((ROOT / "config/robot_defaults.yaml").read_text())
    n = 5
    arrays = dict(joint_pos=np.tile(defaults["default_joint_pos"], (n, 1)).astype("f4"),
                  joint_vel=np.zeros((n, 29), dtype="f4"),
                  body_pos_w=np.zeros((n, 30, 3), dtype="f4"),
                  body_quat_w=np.tile([1., 0., 0., 0.], (n, 30, 1)).astype("f4"),
                  body_lin_vel_w=np.zeros((n, 30, 3), dtype="f4"),
                  body_ang_vel_w=np.zeros((n, 30, 3), dtype="f4"), fps=np.array([50.]),
                  joint_names=np.array(JOINT_NAMES, dtype="S"), body_names=np.array(BODY_NAMES, dtype="S"))
    arrays["joint_pos"][2, 0] += .2
    source = tmp_path / "clip.npz"
    np.savez(source, **arrays)
    return source, arrays


def test_native_reference_preserves_training_arrays_without_double_bridges(tmp_path):
    from instanttrack_deploy import prepare_reference
    source, expected = nominal_motion(tmp_path)
    actual, report = prepare_reference(source, tmp_path / "runtime/motions")
    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        np.testing.assert_array_equal(actual[key], expected[key])
    assert report["motion_values_changed"] is False
    assert report["frames"] == 5


def test_unprepared_motion_is_rejected_instead_of_silently_retimed(tmp_path):
    from instanttrack_deploy import prepare_reference
    source, arrays = nominal_motion(tmp_path)
    arrays["joint_pos"][0, 0] += .4
    np.savez(source, **arrays)
    with pytest.raises(ValueError, match="标称"):
        prepare_reference(source, tmp_path / "motions")


def test_moving_terminal_reference_is_not_allowed_for_hardware_hold(tmp_path):
    from instanttrack_deploy import prepare_reference
    source, arrays = nominal_motion(tmp_path)
    arrays["joint_vel"][-1, 1] = 1.
    np.savez(source, **arrays)
    with pytest.raises(ValueError, match="速度"):
        prepare_reference(source, tmp_path / "motions")


def test_native_profile_uses_actual_metadata_and_preserves_hardware_torque_caps():
    from instanttrack_deploy import controller_profile
    defaults = yaml.safe_load((ROOT / "config/robot_defaults.yaml").read_text())
    metadata = dict(effort_limit=[50.] * 29)
    cfg = controller_profile(ROOT / "config/policy/instanttrack_wbo", ROOT / "config/clips/instanttrack_wbo/motions",
                             metadata, defaults["default_joint_pos"], real_robot=True)
    state = cfg["FSM"]["Wbc_Tracking"]
    assert state["policy_backend"] == "instanttrack"
    assert state["end_state"] == "Hold" and state["auto_play_on_entry"]
    assert state["deadman"] == "" and cfg["safety"]["require_held_deadman"] is False
    assert state["pd_torque_clipping"]["fraction"] == .98
    assert state["pd_torque_clipping"]["joint_max_torque"][0] == 50.
    assert state["pd_torque_clipping"]["joint_max_torque"][20] == 8.6
    assert cfg["safety"]["require_tick_progress"]
    assert "max_temperature" not in cfg["safety"]
    assert cfg["safety"]["max_casing_temperature"] == 85.
    assert cfg["safety"]["max_winding_temperature"] == 120.


def test_sim2sim_command_cannot_use_robot_nic():
    from instanttrack_deploy import controller_command
    command = controller_command(Path("/tmp/controller.yaml"), real_robot=False)
    assert command[-3:] == ["--network", "lo", "--sim-reference-start"]
    assert "--real-robot" not in command


def test_packaged_sim_and_real_reference_values_are_identical(tmp_path):
    from instanttrack_deploy import BUNDLE, default_motion, prepare_run
    if not (BUNDLE / "bundle_manifest.json").is_file():
        pytest.skip("InstantTrack bundle has not been exported on this machine")
    prepared = []
    for real in (False, True):
        config, _ = prepare_run(BUNDLE, None, tmp_path / str(real), real_robot=real)
        state = yaml.safe_load(config.read_text())["FSM"]["Wbc_Tracking"]
        manifest = yaml.safe_load((Path(state["clips_dir"]) / "manifest.yaml").read_text())
        path = Path(state["clips_dir"]) / manifest["clips"][0]["file"]
        with np.load(path, allow_pickle=False) as arrays:
            prepared.append({k: arrays[k].copy() for k in arrays.files})
    with np.load(default_motion(BUNDLE), allow_pickle=False) as original:
        for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            np.testing.assert_array_equal(prepared[0][key], original[key])
            np.testing.assert_array_equal(prepared[1][key], original[key])
