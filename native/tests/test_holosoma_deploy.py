from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_fallback_is_opt_in_and_does_not_replace_tracking():
    from instanttrack_deploy import controller_profile
    nominal = yaml.safe_load((ROOT / "config/robot_defaults.yaml").read_text())["default_joint_pos"]
    cfg = controller_profile(ROOT / "config/policy/instanttrack_wbo", ROOT / "config/clips",
                             dict(effort_limit=[50.] * 29), nominal,
                             fallback_policy=ROOT / "config/policy/holosoma_g1_ppo")
    assert cfg["FSM"]["_"]["HolosomaLoco"]["id"] == 4
    assert cfg["FSM"]["FixStand"]["transitions"]["HolosomaLoco"] == "RT + left"
    assert cfg["FSM"]["Wbc_Tracking"]["transitions"]["HolosomaLoco"] == "RT + left"
    assert cfg["FSM"]["Wbc_Tracking"]["clip_prev"] == ""
    assert cfg["FSM"]["Wbc_Tracking"]["policy_backend"] == "instanttrack"
    assert cfg["FSM"]["HolosomaLoco"]["transitions"]["Wbc_Tracking"] == "RT + A"
    assert cfg["safety"]["max_winding_temperature"] == 120
    assert cfg["safety"]["require_held_deadman"] is False


def test_default_profile_still_only_has_original_states():
    from instanttrack_deploy import controller_profile
    cfg = controller_profile(ROOT / "config/policy/instanttrack_wbo", ROOT / "config/clips",
                             dict(effort_limit=[50.] * 29), [0.] * 29)
    assert "HolosomaLoco" not in cfg["FSM"]["_"]


def test_wrong_fallback_joint_order_is_rejected(tmp_path):
    from instanttrack_deploy import controller_profile
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(dict(joint_names=["wrong"] * 29)))
    with pytest.raises(ValueError, match="joint"):
        controller_profile(ROOT / "config/policy/instanttrack_wbo", ROOT / "config/clips",
                           dict(effort_limit=[50.] * 29), [0.] * 29, fallback_policy=tmp_path)


def test_automatic_fallback_entry_is_never_allowed_on_hardware(tmp_path):
    from instanttrack_deploy import HOLOSOMA_BUNDLE, prepare_run
    with pytest.raises(ValueError, match="loopback"):
        prepare_run(tmp_path, None, tmp_path / "out", real_robot=True,
                    fallback_policy=HOLOSOMA_BUNDLE, start_holosoma=True)


def test_dual_policy_profile_keeps_reference_and_temperature_limits(tmp_path):
    from instanttrack_deploy import HOLOSOMA_BUNDLE, prepare_run
    bundle = ROOT / "config/policy/instanttrack_wbo_70000_stand"
    if not bundle.is_dir():
        pytest.skip("Latest local tracking bundle unavailable")
    path, _ = prepare_run(bundle, None, tmp_path, fallback_policy=HOLOSOMA_BUNDLE, start_holosoma=True)
    cfg = yaml.safe_load(path.read_text())
    assert cfg["simulation_initial_state"] == "HolosomaLoco"
    assert cfg["FSM"]["Wbc_Tracking"]["end_state"] == "Hold"
    assert cfg["safety"]["require_tick_progress"] is True
    assert cfg["safety"]["max_casing_temperature"] == 85
    assert cfg["safety"]["max_winding_temperature"] == 120
    assert cfg["FSM"]["Wbc_Tracking"]["entry_blend_s"] == .5
