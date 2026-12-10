"""Static lifecycle contract for the DDC experiment profile."""
import unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / 'native/config/ddc_wbo_recovery/controller.yaml'


class StandingFlowTest(unittest.TestCase):
    def setUp(self):
        self.fsm = yaml.safe_load(PROFILE.read_text())['FSM']

    def test_same_zero_speed_policy_at_both_ends(self):
        self.assertEqual(self.fsm['_']['FixStand']['type'], 'DdcNominalReady')
        self.assertEqual(self.fsm['_']['HolosomaLoco']['type'], 'DdcNominalReady')
        initial = self.fsm['FixStand']['standing_policy_dir']
        self.assertEqual(self.fsm['HolosomaLoco']['standing_policy_dir'], initial)
        self.assertEqual(self.fsm['HolosomaLoco']['policy_dir'], initial)

    def test_operator_starts_only_from_standing(self):
        self.assertEqual(self.fsm['Passive']['transitions'], {'FixStand': 'LT + up'})
        for state in ('FixStand', 'HolosomaLoco'):
            self.assertEqual(self.fsm[state]['transitions']['Wbc_Tracking'], 'RT + A')
            self.assertEqual(self.fsm[state]['transitions']['Passive'], 'LT + B.on_pressed')
        self.assertNotIn('HolosomaLoco', self.fsm['FixStand']['transitions'])
        self.assertTrue(self.fsm['Wbc_Tracking']['auto_play_on_entry'])
        self.assertEqual(self.fsm['Wbc_Tracking']['end_state'], 'HolosomaLoco')

    def test_terminal_and_emergency_guards_remain(self):
        tracking = self.fsm['Wbc_Tracking']
        self.assertEqual(tracking['transitions']['Passive'], 'LT + B.on_pressed')
        self.assertEqual(tracking['transitions']['HolosomaLoco'], 'RT + left')
        self.assertGreaterEqual(tracking['terminal_hold_s'], .5)
        self.assertEqual(tracking['terminal_timeout_s'], 3.)
        self.assertTrue(tracking['nominal_lifecycle'])
        self.assertTrue(tracking['pd_torque_clipping']['enabled'])


if __name__ == '__main__':
    unittest.main()
