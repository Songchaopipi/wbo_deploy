from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_tracking_comparison import runtime_environment
from sim_tracking_start import prepare_sim_start

BINARY = ROOT / "build-sim2sim/wbc_g1_ctrl"
SUITE = ROOT / "config/comparisons/rotation_tracking"


@unittest.skipUnless(BINARY.is_file() and (SUITE / "catalog.json").is_file(),
                     "requires the native controller and verified comparison suite")
class FinalHoldPreflightTest(unittest.TestCase):
    def preflight(self, *options):
        with tempfile.TemporaryDirectory() as directory:
            config, _ = prepare_sim_start(SUITE, "advanced_tracking", "wbo", 4,
                                           Path(directory) / "runtime")
            content = yaml.safe_load(config.read_text())
            content["FSM"]["Wbc_Tracking"]["end_state"] = "Hold"
            config.write_text(yaml.safe_dump(content))
            return subprocess.run(
                [str(BINARY), "--config", str(config), "--preflight", *options],
                cwd=ROOT, env=runtime_environment(), text=True, capture_output=True,
                timeout=30,
            )

    def test_moving_endpoint_can_be_frozen_only_in_explicit_loopback_simulation(self):
        result = self.preflight("--network", "lo", "--sim-reference-start")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("end=Hold", result.stdout)

    def test_hardware_still_rejects_a_moving_endpoint(self):
        result = self.preflight("--real-robot")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("stationary endpoint", result.stdout + result.stderr)

    def test_simulation_hold_cannot_be_enabled_on_a_robot_interface(self):
        result = self.preflight("--network", "eno1", "--sim-reference-start")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("forbidden on hardware", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
