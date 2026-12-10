import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SuperMimicCppFsmTest(unittest.TestCase):
    def run_controller(self, *options):
        environment = dict(os.environ)
        environment['LD_LIBRARY_PATH'] = str(ROOT / 'thirdparty/onnxruntime-linux-x64-1.22.0/lib') + ':/opt/unitree_robotics/lib'
        return subprocess.run([str(ROOT / 'build-sim2sim/wbc_g1_ctrl'), '--preflight',
                               '--config', str(ROOT / 'config/supermimic_wbo_recovery_12000/controller.yaml'),
                               *options], cwd=ROOT, env=environment, text=True, capture_output=True, timeout=30)

    def test_original_cpp_controller_accepts_supermimic_dual_input_policy(self):
        result = self.run_controller('--network', 'lo', '--sim-reference-start')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('backend=supermimic', result.stdout)
        self.assertIn('obs=99', result.stdout)
        self.assertIn('history=10', result.stdout)
        self.assertIn('goal=730', result.stdout)
        self.assertIn('no DDS initialized', result.stdout)

    def test_simulation_reference_start_is_still_forbidden_on_hardware(self):
        result = self.run_controller('--network', 'eno1', '--sim-reference-start')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('forbidden on hardware', result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
