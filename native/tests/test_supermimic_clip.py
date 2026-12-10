import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_supermimic_clip import select_clip


class SuperMimicClipTest(unittest.TestCase):
    def test_selects_exact_group_and_original_clip_index(self):
        entries = [dict(group='dancing', clip_index=2, path='config/clips/two.npz'),
                   dict(group='dancing', clip_index=1, path='config/clips/one.npz')]
        self.assertEqual(select_clip({'clips': entries}, 'dancing', 1)['path'], 'config/clips/one.npz')

    def test_missing_entry_is_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            select_clip({'clips': []}, 'dancing', 5)

    def test_uses_existing_local_group_numbering(self):
        catalog = {'groups': {'advanced_tracking': {'clips': [
            dict(rank=4, name='idle_loop', file='advanced_tracking/motions/idle_loop.npz', sha256='abc')
        ]}}}
        entry = select_clip(catalog, 'advanced_tracking', 4)
        self.assertEqual(entry['motion_name'], 'idle_loop')
        self.assertEqual(entry['path'], 'config/comparisons/rotation_tracking/advanced_tracking/motions/idle_loop.npz')
        self.assertEqual(entry['sha256'], 'abc')


if __name__ == '__main__':
    unittest.main()
