import sys
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'evaluation/compare_tracking'),
                str(ROOT.parent.parent / 'supermimic_vibed')]


@unittest.skipIf(torch is None, 'optional Torch dependency')
class CommonTrackingMetricTest(unittest.TestCase):
    def state(self):
        return dict(q=torch.zeros(1, 29), dq=torch.zeros(1, 29), p=torch.zeros(1, 3),
                    body_p=torch.zeros(1, 30, 3), body_R=torch.eye(3).repeat(1, 30, 1, 1))

    def test_identical_states_have_zero_error(self):
        from metrics import measure
        values, failed, numerical = measure(self.state(), self.state())
        self.assertFalse(bool(failed.any()))
        self.assertFalse(bool(numerical.any()))
        torch.testing.assert_close(values[:, :8], torch.zeros(1, 8))

    def test_yaw_error_does_not_count_as_physical_fall(self):
        from metrics import measure
        actual, reference = self.state(), self.state()
        actual['body_R'][:, :, 0, 0] = -1
        actual['body_R'][:, :, 1, 1] = -1
        values, failed, _ = measure(actual, reference)
        self.assertFalse(bool(failed.any()))
        self.assertAlmostEqual(float(values[0, 0].abs()), torch.pi, places=5)

    def test_height_failure_is_identical_for_either_policy(self):
        from metrics import measure
        actual, reference = self.state(), self.state()
        actual['body_p'][:, :, 2] += .26
        self.assertTrue(bool(measure(actual, reference)[1].all()))


if __name__ == '__main__':
    unittest.main()
