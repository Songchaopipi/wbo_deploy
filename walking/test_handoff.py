"""H1 startup regression. Real DDS participants below use only lo, domain 188."""
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.qos import Policy, Qos
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import Error_

import handoff
import g1_common as gc
from g1_walking_runner import COMBOS, Robot


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(stale_ms=100, max_temp=70)
        self.state = unitree_hg_msg_dds__LowState_()
        self.state.mode_machine = 5
        self.robot = SimpleNamespace(latest=lambda: (self.state, time.monotonic()), bad_crc=0, damp_reason=None)
        self.query = Mock(return_value=(0, "", {"form": "0", "name": ""}))
        self.probe = Mock()
        self.confirm = Mock(return_value="H1")

    def rejected(self):
        with patch.object(handoff, "DataWriter") as factory:
            with self.assertRaises(RuntimeError):
                handoff.open_checked_writer(self.robot, self.args, self.probe, self.query, self.confirm)
            factory.assert_not_called()

    def test_unknown_rpc_and_ai(self):
        for reply in ((3102, None, None), (0, "", {}), (0, "", {"form": "?", "name": ""}),
                      (0, "ai", {"form": "0", "name": "ai"})):
            with self.subTest(reply=reply):
                self.query.return_value = reply
                self.rejected()

    def test_failed_discovery(self):
        self.probe.check.side_effect = RuntimeError("discovery unavailable")
        self.rejected()

    def test_bad_crc(self):
        from unitree_sdk2py.utils.crc import CRC
        self.robot.args = SimpleNamespace(domain=0)
        self.robot.crc = CRC()
        self.state.crc = self.robot.crc.Crc(self.state) ^ 1
        Robot._on_state(self.robot, self.state)
        self.assertEqual(self.robot.bad_crc, 1)
        self.rejected()

    def test_stale(self):
        self.robot.latest = lambda: (self.state, time.monotonic() - 1)
        self.rejected()

    def test_changes_during_confirmation(self):
        def change(_):
            self.state.mode_machine = 4
            return "H1"
        self.confirm.side_effect = change
        self.rejected()
        self.assertEqual(self.query.call_count, 2)

    def test_pr_buttons_and_temperature(self):
        self.state.mode_pr = 1
        self.rejected()
        self.state.mode_pr = 0
        self.state.motor_state[0].temperature[0] = 90
        self.rejected()
        self.state.motor_state[0].temperature[0] = 25
        self.state.wireless_remote[2] = 1
        self.rejected()

    def test_loss_of_ownership_stops_damping_too(self):
        writer = Mock()
        self.robot.stop = threading.Event()
        self.probe.stop_reason.return_value = None
        gate = handoff.GuardedWriter(self.robot, self.probe, writer)
        self.probe.check.side_effect = RuntimeError("new writer")
        gate.monitor()
        self.assertTrue(self.robot.stop.is_set())
        self.assertFalse(gate.Write(unitree_hg_msg_dds__LowCmd_()))
        writer.write.assert_not_called()

    def test_discovery_cache_retains_live_and_removes_disposed(self):
        from cyclonedds.core import InstanceState
        a = SimpleNamespace(key="a", sample_info=SimpleNamespace(valid_data=True, instance_state=InstanceState.Alive))
        b = SimpleNamespace(key="b", sample_info=SimpleNamespace(valid_data=True, instance_state=InstanceState.Alive))
        dead = SimpleNamespace(key="a", sample_info=SimpleNamespace(valid_data=False, instance_state=InstanceState.NotAliveDisposed))
        reader = Mock()
        reader.take.side_effect = [[a], [], [b, dead], []]
        cache = handoff.DiscoveryCache(reader)
        self.assertEqual(cache.refresh(), [a])
        self.assertEqual(cache.refresh(), [a])
        self.assertEqual(cache.refresh(), [b])
        self.assertEqual(cache.refresh(), [b])
        reader.read.assert_not_called()

    def test_estop_service_state_validation(self):
        states = (0, [
            {"name": "ai_sport", "status": 1},
            {"name": "emergency_stop", "status": 0},
            {"name": "robot_state", "status": 0},
            {"name": "motion_switcher", "status": 0},
        ])
        handoff.check_safety_services(states)
        for bad in ((3102, None), (0, states[1][1:]), (0, [dict(s, status=0) for s in states[1]])):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                handoff.check_safety_services(bad)

    def test_python_sdk_release_result(self):
        with patch("unitree_sdk2py.comm.motion_switcher.motion_switcher_client.MotionSwitcherClient") as client:
            client.return_value.ReleaseMode.return_value = (0, None)
            self.assertEqual(handoff.release_motion_mode(), 0)
            client.return_value.ReleaseMode.assert_called_once()

    def test_official_mode_release_requires_confirmation(self):
        self.query.return_value = (0, "ai", {"form": "0", "name": "ai"})
        release = Mock(return_value=0)
        self.probe.safety_candidate = {"writer": "safety"}
        service_query = Mock(return_value=(0, [
            {"name": "ai_sport", "status": 1},
            {"name": "emergency_stop", "status": 0},
            {"name": "robot_state", "status": 0},
            {"name": "motion_switcher", "status": 0},
        ]))
        self.confirm.return_value = "no"
        with self.assertRaises(RuntimeError):
            handoff.authorize(self.robot, self.args, self.probe, self.query, self.confirm,
                              service_query=service_query, release=release)
        release.assert_not_called()

    def test_firmware_safety_writer_and_stop_event_loopback(self):
        # Create a separate loopback-only DDS domain for the simulated firmware.
        domain = Domain(189, '<CycloneDDS><Domain><General><Interfaces>'
                            '<NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>')
        probe = handoff.Discovery(189)

        def participant(name):
            return DomainParticipant(189, qos=Qos(
                Policy.Property("__ProcessName", name),
                Policy.Property("__Hostname", "G1 simulated"),
                Policy.Property("__NetworkAddresses", "udp/127.0.0.1:12345@1")))

        peer, firmware = participant("basic_service"), participant("emergency_stop")
        state_writer = DataWriter(peer, Topic(peer, "rt/lowstate", LowState_))
        command_reader = DataReader(peer, Topic(peer, "rt/lowcmd", LowCmd_),
                                    qos=Qos(Policy.Reliability.BestEffort))
        firmware_writer = DataWriter(firmware, Topic(firmware, "rt/lowcmd", LowCmd_))
        firmware_state_reader = DataReader(firmware, Topic(firmware, "rt/lowstate", LowState_))
        report_writer = DataWriter(firmware, Topic(firmware, "rt/lf/emergency_stop", Error_))
        time.sleep(.25)
        evidence = probe.inspect()
        self.assertEqual(evidence["estop_writers"], [str(firmware_writer.guid)])
        self.assertEqual(evidence["unknown_writers"], [])
        self.assertIsNotNone(evidence["estop_participant"])
        with self.assertRaises(RuntimeError):
            probe.check()
        services = Mock(return_value=(0, [
            {"name": "ai_sport", "status": 1},
            {"name": "emergency_stop", "status": 0},
            {"name": "robot_state", "status": 0},
            {"name": "motion_switcher", "status": 0},
        ]))
        mode = Mock(side_effect=[(0, "ai", {"form": "0", "name": "ai"}),
                                 (0, "ai", {"form": "0", "name": "ai"}),
                                 (0, "", {"form": "0", "name": ""})])
        release = Mock(return_value=0)
        own = handoff.open_checked_writer(self.robot, self.args, probe, mode, lambda _: "RELEASE",
                                          service_query=services, release=release)
        release.assert_called_once()
        self.robot.stop = threading.Event()
        gate = handoff.GuardedWriter(self.robot, probe, own)
        self.assertTrue(gate.Write(unitree_hg_msg_dds__LowCmd_()))
        time.sleep(.05)
        self.assertIsNone(probe.stop_reason())
        # An official emergency event alone must preclude all further sends.
        report_writer.write(Error_(1000, 1))
        deadline = time.monotonic() + 1
        while not probe.stop_reason() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertIn("emergency-stop", probe.stop_reason())
        self.assertFalse(gate.Write(unitree_hg_msg_dds__LowCmd_()))
        self.assertTrue(self.robot.stop.is_set())
        self.assertFalse(gate.Write(unitree_hg_msg_dds__LowCmd_()))

        # Even if a foreign writer advertises an emergency topic, its process name
        # and robot-participant relationship must be checked.
        other = participant("unrelated_controller")
        other_writer = DataWriter(other, Topic(other, "rt/lowcmd", LowCmd_))
        other_report = DataWriter(other, Topic(other, "rt/lf/emergency_stop", Error_))
        time.sleep(.15)
        self.assertIn(str(other_writer.guid), probe.inspect(own.guid)["unknown_writers"])

    def test_single_instance(self):
        fd = handoff.instance_lock()
        try:
            with self.assertRaises(BlockingIOError):
                handoff.instance_lock()
        finally:
            os.close(fd)

    def test_policy_debounce(self):
        detector = gc.ComboDebounce(COMBOS)
        t = 0.
        def hold(mask):
            nonlocal t
            result = []
            for _ in range(30):
                t += .01
                result.extend(detector.update(mask, t))
            return result
        self.assertEqual(hold(COMBOS["policy"]), [])
        hold(0)
        self.assertEqual(hold(gc.combo_mask("R1", "A")), [])
        hold(0)
        self.assertEqual(hold(gc.combo_mask("R2", "A")), ["policy"])

    def test_real_dds_readers_and_competitors(self):
        gc.init_dds(188, "lo")
        self.probe = handoff.Discovery(188)
        peer = DomainParticipant(188)
        state_writer = DataWriter(peer, Topic(peer, "rt/lowstate", LowState_))
        topic = Topic(peer, "rt/lowcmd", LowCmd_)
        command_reader = DataReader(peer, topic, qos=Qos(Policy.Reliability.BestEffort))
        time.sleep(.2)
        self.assertIn(str(state_writer.guid), self.probe.check()["state_writers"])
        self.assertIn(str(command_reader.guid), self.probe.check()["command_readers"])
        own = handoff.open_checked_writer(self.robot, self.args, self.probe, self.query, self.confirm)
        own.write(unitree_hg_msg_dds__LowCmd_())
        time.sleep(.1)
        self.assertEqual(self.probe.check(own.guid)["observed_messages"], 0)
        del own
        time.sleep(.1)
        foreign = []
        def compete(_):
            foreign.append(DataWriter(peer, topic))
            time.sleep(.15)
            return "H1"
        self.confirm.side_effect = compete
        # Patch only the handoff factory. The simulated competitor uses the real DDS class.
        self.rejected()
        silent = self.probe.inspect()
        self.assertIn(str(foreign[0].guid), silent["foreign_writers"])
        self.assertEqual(silent["observed_messages"], 0)
        self.rejected()
        foreign[0].write(unitree_hg_msg_dds__LowCmd_())
        time.sleep(.1)
        self.assertGreater(self.probe.inspect()["observed_messages"], 0)
        self.rejected()


if __name__ == "__main__":
    unittest.main(verbosity=2)
