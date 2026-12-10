import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_supermimic_real import prepare as prepare_real
from run_supermimic_sim2sim import DEFAULT_BUNDLE, DEFAULT_CLIP, ROOT, prepare as prepare_sim
from supermimic_reference import stationary_tail


class StationaryTailTest(unittest.TestCase):
    def test_preserves_path_and_stops_all_reference_velocities(self):
        frames = 101
        position = np.linspace(0., 2., frames, dtype=np.float32)
        arrays = {
            'fps': np.array([50.]),
            'joint_pos': np.repeat(position[:, None], 29, axis=1),
            'joint_vel': np.ones((frames, 29), dtype=np.float32),
            'body_pos_w': np.broadcast_to(position[:, None, None], (frames, 30, 3)).copy(),
            'body_quat_w': np.tile([1., 0., 0., 0.], (frames, 30, 1)).astype(np.float32),
            'body_lin_vel_w': np.ones((frames, 30, 3), dtype=np.float32),
            'body_ang_vel_w': np.ones((frames, 30, 3), dtype=np.float32),
        }
        result = stationary_tail(arrays)
        self.assertEqual(len(result['joint_pos']), frames + 50)
        for key in ('joint_pos', 'body_pos_w', 'body_quat_w'):
            np.testing.assert_array_equal(result[key][:51], arrays[key][:51])
            np.testing.assert_allclose(result[key][-1], arrays[key][-1], atol=1e-6)
        for key in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
            np.testing.assert_array_equal(result[key][-1], 0.)
            self.assertTrue(np.all(np.diff(result[key][50:, ...], axis=0) <= 1e-6))
        np.testing.assert_allclose(np.linalg.norm(result['body_quat_w'], axis=-1), 1., atol=1e-6)
        self.assertTrue(np.all(np.diff(result['joint_pos'][:, 0]) >= 0.))
        self.assertEqual(len(arrays['joint_pos']), frames)

    def test_rejects_short_clips(self):
        with self.assertRaises(ValueError):
            stationary_tail({'fps': np.array([50.]), 'joint_pos': np.zeros((10, 29))})

    def test_sim_and_real_use_identical_stopped_references(self):
        args = SimpleNamespace(policy_dir=DEFAULT_BUNDLE, clip=DEFAULT_CLIP)
        with tempfile.TemporaryDirectory(prefix='reference-parity-', dir=ROOT) as directory:
            parent = Path(directory)
            sim_output, real_output = parent / 'sim', parent / 'real'
            sim_output.mkdir()
            real_output.mkdir()
            sim_config, _ = prepare_sim(args, sim_output)
            real_config = prepare_real(real_output)
            arrays = []
            for config_path in (sim_config, real_config):
                config = yaml.safe_load(config_path.read_text())
                state = config['FSM']['Wbc_Tracking']
                self.assertEqual(state['end_state'], 'Hold')
                self.assertTrue(state['auto_play_on_entry'])
                clips_dir = ROOT / state['clips_dir']
                manifest = yaml.safe_load((clips_dir / 'manifest.yaml').read_text())
                with np.load(clips_dir / manifest['clips'][0]['file'], allow_pickle=False) as motion:
                    arrays.append({key: motion[key].copy() for key in motion.files})
                nominal = yaml.safe_load((ROOT / 'config/robot_defaults.yaml').read_text())['default_joint_pos']
                np.testing.assert_allclose(config['FSM']['FixStand']['qs'][-1], nominal, atol=1e-7)
            with np.load(DEFAULT_CLIP, allow_pickle=False) as original:
                expected_frames = len(original['joint_pos']) + 300
                np.testing.assert_allclose(arrays[0]['joint_pos'][0], nominal, atol=1e-7)
                np.testing.assert_allclose(arrays[0]['joint_pos'][-1], original['joint_pos'][-1], atol=1e-6)
            self.assertEqual(len(arrays[0]['joint_pos']), expected_frames)
            for key in arrays[0]:
                np.testing.assert_array_equal(arrays[0][key], arrays[1][key], err_msg=key)
            for key in ('joint_vel', 'body_lin_vel_w', 'body_ang_vel_w'):
                np.testing.assert_array_equal(arrays[0][key][0], 0.)
                np.testing.assert_array_equal(arrays[0][key][-1], 0.)
            initial = yaml.safe_load((sim_output / 'initial_state.yaml').read_text())
            np.testing.assert_allclose(initial['joint_pos'], nominal, atol=1e-7)
            np.testing.assert_array_equal(initial['joint_vel'], np.zeros(29))
            np.testing.assert_allclose(initial['root_position_w'][:2], [0., 0.], atol=1e-7)
            np.testing.assert_allclose(initial['root_quaternion_wxyz'], [1., 0., 0., 0.], atol=1e-7)


if __name__ == '__main__':
    unittest.main()
