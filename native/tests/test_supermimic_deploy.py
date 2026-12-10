import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class SuperMimicDeployTest(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts/supermimic_deploy.py"
        self.assertTrue(path.is_file(), "SuperMimic deployment must live inside wbc-g1-deploy")
        spec = importlib.util.spec_from_file_location("supermimic_deploy", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_bundle_is_local_and_uses_the_requested_onnx_not_the_wbt_actor(self):
        module = self.module()
        bundle = ROOT / "config/policy/supermimic_wbo_recovery_12000"
        config = module.validate_bundle(bundle)
        self.assertEqual(config["iteration"], 12000)
        self.assertEqual(config["obs_dim"], 99)
        self.assertEqual(config["history_length"], 10)
        self.assertIn("wbo_recovery/ckpt_012000.pt", config["source_checkpoint"])
        self.assertTrue((bundle / "robot/scene.xml").is_file())
        self.assertTrue((ROOT / "sim2sim/plant/build/unitree_mujoco_wbc").is_file())

    def test_changed_artifact_is_rejected_without_loading_source_checkpoint(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "params").mkdir()
            (root / "params/policy.onnx").write_bytes(b"original")
            manifest = {"files": {"params/policy.onnx": {"sha256": module.sha256(root / "params/policy.onnx")}}}
            (root / "bundle_manifest.json").write_text(json.dumps(manifest))
            (root / "params/policy.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                module.validate_bundle(root)

    def test_loopback_is_not_a_configurable_robot_interface(self):
        self.assertEqual(self.module().DDS_INTERFACE, "lo")

    def test_camera_centers_on_actual_reference_start_without_changing_dynamics(self):
        module = self.module()
        source = ROOT / 'config/policy/supermimic_wbo_recovery_12000/robot/scene.xml'
        with tempfile.TemporaryDirectory() as directory:
            output = module.prepare_view_scene(source, Path(directory), [-11., -1., .78], [1., 0., 0., 0.])
            before, after = ET.parse(source).getroot(), ET.parse(output).getroot()
            self.assertEqual(after.find('statistic').get('center'), '-11 -1 0.68')
            self.assertAlmostEqual(float(after.find('statistic').get('extent')), 1.4)
            self.assertEqual(after.find('visual/global').get('elevation'), '-15')
            self.assertEqual(after.find('visual/global').get('azimuth'), '135')
            for section in ('worldbody', 'actuator', 'option', 'sensor', 'contact'):
                self.assertEqual(ET.tostring(before.find(section)), ET.tostring(after.find(section)))
            self.assertTrue(Path(after.find('compiler').get('meshdir')).is_absolute())

    def test_standalone_preflight_does_not_import_training_frameworks(self):
        code = '''
import sys, runpy
from pathlib import Path
class RejectTrainingImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'isaaclab', 'supermimic'}:
            raise AssertionError('Training dependency imported: ' + fullname)
sys.meta_path.insert(0, RejectTrainingImports())
sys.argv = ['run_supermimic_sim2sim.py', '--preflight']
runpy.run_path('scripts/run_supermimic_sim2sim.py', run_name='__main__')
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('no DDS initialized', result.stdout)


if __name__ == "__main__":
    unittest.main()
