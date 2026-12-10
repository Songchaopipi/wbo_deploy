"""H1 ownership checks, including the firmware emergency-stop channel."""
import ctypes
import fcntl
import ipaddress
import os
import threading
import time

from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication, BuiltinTopicDcpsSubscription, BuiltinTopicDcpsParticipant
from cyclonedds.core import InstanceState, Listener
from cyclonedds.domain import DomainParticipant
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.qos import Qos, Policy
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import Error_


def instance_lock():
    fd = os.open("/run/lock/nwbo-g1-h1.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd  # keep for the lifetime of the process


class DiscoveryCache:
    """Maintain a live DDS discovery snapshot using only new lifecycle samples."""

    def __init__(self, reader):
        self.reader = reader
        self.live = {}

    def refresh(self):
        data = self.reader.take(4096)
        if len(data) == 4096:
            raise RuntimeError("DDS discovery truncated")
        for endpoint in data:
            info = endpoint.sample_info
            if info.valid_data and info.instance_state == InstanceState.Alive:
                self.live[endpoint.key] = endpoint
            else:
                self.live.pop(endpoint.key, None)
        return list(self.live.values())


class Discovery:
    def __init__(self, domain):
        self.participant = DomainParticipant(domain)
        self.publications = BuiltinDataReader(self.participant, BuiltinTopicDcpsPublication)
        self.subscriptions = BuiltinDataReader(self.participant, BuiltinTopicDcpsSubscription)
        self.participants = BuiltinDataReader(self.participant, BuiltinTopicDcpsParticipant)
        self.publication_cache = DiscoveryCache(self.publications)
        self.subscription_cache = DiscoveryCache(self.subscriptions)
        self.participant_cache = DiscoveryCache(self.participants)
        self.topic = Topic(self.participant, "rt/lowcmd", LowCmd_)
        self.matched_handles = set()
        self.ambiguous_match = False
        self.lowcmd_activity = threading.Event()
        self.estop_activity = threading.Event()
        self.safety_candidate = None
        self.approved_safety = None
        self.messages = 0
        self.estop_messages = 0
        self.match_lock = threading.Lock()

        def on_match(reader, status):
            with self.match_lock:
                if status.current_count_change > 0:
                    if status.current_count_change != 1:
                        self.ambiguous_match = True
                    self.matched_handles.add(int(status.last_publication_handle) & ((1 << 64) - 1))

        def on_lowcmd(reader):
            self.lowcmd_activity.set()

        def on_estop(reader):
            self.estop_activity.set()

        self.reader = DataReader(self.participant, self.topic,
                                 qos=Qos(Policy.Reliability.BestEffort, Policy.History.KeepLast(64),
                                         Policy.IgnoreLocal.Participant),
                                 listener=Listener(on_subscription_matched=on_match, on_data_available=on_lowcmd))
        self.estop_topic = Topic(self.participant, "rt/lf/emergency_stop", Error_)
        self.estop_reader = DataReader(self.participant, self.estop_topic,
                                      qos=Qos(Policy.Reliability.Reliable(max_blocking_time=100_000_000)),
                                      listener=Listener(on_data_available=on_estop))

    @staticmethod
    def property(participant, name):
        if participant is None:
            return ""
        prop = participant.qos[Policy.Property(name, "")]
        return prop.value if prop is not None else ""

    @classmethod
    def addresses(cls, participant):
        """Unicast IPv4 locators, excluding multicast and non-IP transport entries."""
        addresses = set()
        for item in cls.property(participant, "__NetworkAddresses").split(","):
            if not item.startswith("udp/"):
                continue
            try:
                addr = ipaddress.IPv4Address(item[4:].split(":")[0])
            except ValueError:
                continue
            if not addr.is_multicast and not addr.is_unspecified:
                addresses.add(str(addr))
        return addresses

    @classmethod
    def identify_safety(cls, commands, states, pubs, subs, participants):
        # Identity is inferred from a complete, consistent discovery snapshot of the actual G1.
        # Do not accept an arbitrary writer just because it also advertises an emergency topic.
        if len(states) != 1:
            return None
        source = participants.get(states[0].participant_key)
        if cls.property(source, "__ProcessName") != "basic_service":
            return None
        candidates = []
        for cmd in commands:
            pid = cmd.participant_key
            participant = participants.get(pid)
            if cls.property(participant, "__ProcessName") != "emergency_stop":
                continue
            if cls.property(participant, "__Hostname") != cls.property(source, "__Hostname"):
                continue
            addresses = cls.addresses(participant) & cls.addresses(source)
            if not addresses or pid == states[0].participant_key:
                continue
            reports = [e for e in pubs if e.participant_key == pid and
                       e.topic_name == "rt/lf/emergency_stop" and
                       e.type_name == "unitree_go::msg::dds_::Error_"]
            state_readers = [e for e in subs if e.participant_key == pid and
                             e.topic_name == "rt/lowstate" and
                             e.type_name == "unitree_hg::msg::dds_::LowState_"]
            if (len(reports) != 1 or not state_readers or cmd.type_name != "unitree_hg::msg::dds_::LowCmd_"
                    or not isinstance(reports[0].qos[Policy.Reliability], Policy.Reliability.Reliable)
                    or not isinstance(cmd.qos[Policy.Reliability], Policy.Reliability.Reliable)):
                continue
            candidates.append(dict(writer=str(cmd.key), handle=cmd.sample_info.instance_handle,
                                   participant=str(pid), report=str(reports[0].key),
                                   report_handle=reports[0].sample_info.instance_handle, addresses=sorted(addresses)))
        return candidates[0] if len(candidates) == 1 else None

    def inspect(self, own=None):
        pubs = self.publication_cache.refresh()
        subs = self.subscription_cache.refresh()
        participants = {e.key: e for e in self.participant_cache.refresh()}
        state_endpoints = [e for e in pubs if e.topic_name == "rt/lowstate"
                           and e.type_name == "unitree_hg::msg::dds_::LowState_"]
        states = [str(e.key) for e in state_endpoints]
        sources = {e.participant_key for e in state_endpoints}
        commands = [e for e in pubs if e.topic_name == "rt/lowcmd" and e.key != own]
        peer_endpoints = [e for e in subs if e.topic_name == "rt/lowcmd"
                          and e.type_name == "unitree_hg::msg::dds_::LowCmd_" and e.participant_key in sources
                          and e.qos[Policy.Reliability] == Policy.Reliability.BestEffort]
        peers = [str(e.key) for e in peer_endpoints]
        self.peer_handles = {e.sample_info.instance_handle for e in peer_endpoints}
        self.safety_candidate = self.identify_safety(commands, state_endpoints, pubs, subs, participants)
        self.messages += len(self.reader.take(128))
        self.estop_messages += len(self.estop_reader.take(128))
        with self.match_lock:
            matches = set(self.matched_handles)
        estop = self.safety_candidate
        return dict(state_writers=states, command_readers=peers, foreign_writers=[str(e.key) for e in commands],
                    estop_writers=[estop["writer"]] if estop else [],
                    unknown_writers=[str(e.key) for e in commands if not estop or str(e.key) != estop["writer"]],
                    estop_participant=estop, observed_messages=self.messages,
                    emergency_stop_reports=self.estop_messages,
                    matched_foreign_writer=bool(matches), matched_handles=sorted(matches))

    def approve_safety(self, services):
        check_safety_services(services)
        if not self.safety_candidate:
            raise RuntimeError("Firmware safety endpoint identity unavailable")
        if self.approved_safety is not None and self.safety_candidate != self.approved_safety:
            raise RuntimeError("Firmware safety endpoint changed")
        self.approved_safety = self.safety_candidate.copy()

    def check_estop_match(self):
        if self.approved_safety is None:
            return
        get_matches = self.estop_reader._dll_handle.dds_get_matched_publications
        get_matches.argtypes = (ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
        get_matches.restype = ctypes.c_int32
        handles = (ctypes.c_uint64 * 128)()
        count = get_matches(self.estop_reader._ref, handles, len(handles))
        if not 0 < count <= len(handles) or self.approved_safety["report_handle"] not in handles[:count]:
            raise RuntimeError("Firmware emergency-stop event subscriber is not matched")

    def stop_reason(self):
        if self.estop_activity.is_set():
            return "Firmware emergency-stop event received"
        if self.lowcmd_activity.is_set():
            return "External rt/lowcmd data received"
        with self.match_lock:
            allowed = {self.approved_safety["handle"]} if self.approved_safety else set()
            if self.ambiguous_match or self.matched_handles - allowed:
                return "Unapproved rt/lowcmd writer matched"
        return None

    def check(self, own=None):
        evidence = self.inspect(own)
        approved = self.approved_safety
        allowed = [approved["writer"]] if approved else []
        if (len(evidence["state_writers"]) != 1 or not evidence["command_readers"]
                or evidence["foreign_writers"] != allowed
                or (approved is not None and self.safety_candidate != approved)
                or evidence["observed_messages"] or evidence["emergency_stop_reports"]
                or self.stop_reason()):
            raise RuntimeError(f"DDS ownership unavailable: {evidence}")
        self.check_estop_match()
        return evidence


def check_match(probe, writer):
    """CycloneDDS 0.10 Python omits this public ddsc endpoint matching query."""
    get_matches = writer._dll_handle.dds_get_matched_subscriptions
    get_matches.argtypes = (ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
    get_matches.restype = ctypes.c_int32
    handles = (ctypes.c_uint64 * 128)()
    count = get_matches(writer._ref, handles, len(handles))
    if not 0 < count <= len(handles) or not probe.peer_handles.intersection(handles[:count]):
        raise RuntimeError("No matched LowCmd reader on the LowState participant")


class GuardedWriter:
    def __init__(self, robot, probe, writer):
        self.robot, self.probe, self.writer = robot, probe, writer
        self.send_lock = threading.Lock()
        self.robot.owner_checked_at = time.monotonic()

    def Write(self, sample):
        with self.send_lock:
            reason = self.probe.stop_reason()
            if reason:
                self.robot.ownership_error = reason
                self.robot.stop.set()
            if self.robot.stop.is_set():
                return False
            self.writer.write(sample)
            return True

    def monitor(self):
        try:
            while not self.robot.stop.is_set():
                self.robot.owner_check_stage = "discovery"
                self.probe.check(self.writer.guid)
                self.robot.owner_check_stage = "reader match"
                check_match(self.probe, self.writer)
                self.robot.owner_checked_at = time.monotonic()
                self.robot.owner_check_stage = "wait"
                self.robot.stop.wait(.025)
        except Exception as error:
            with self.send_lock:
                self.robot.ownership_error = str(error)
                self.robot.stop.set()


def check_mode(reply, *, require_released=True):
    code, name, raw = reply
    if (code != 0 or not isinstance(raw, dict) or not isinstance(name, str)
            or raw.get("name") != name or raw.get("form") not in ("0", "")):
        raise RuntimeError(f"Invalid motion service response: {reply}")
    if require_released and name:
        raise RuntimeError(f"MotionSwitcher has not released mode {raw!r}; keep read-only")
    return name


def check_safety_services(reply):
    code, services = reply
    if code != 0 or not isinstance(services, list):
        raise RuntimeError(f"Unable to query G1 service status: {reply}")
    expected = {"ai_sport": 1, "emergency_stop": 0, "robot_state": 0, "motion_switcher": 0}
    # On the upgraded G1, status 0 is running and 1 is stopped (observed before/after debug transition).
    for name, status in expected.items():
        matches = [s for s in services if isinstance(s, dict) and s.get("name") == name]
        if len(matches) != 1 or matches[0].get("status") != status:
            raise RuntimeError(f"Unexpected G1 service state for {name}: {matches}")

def check_state(robot, args):
    import numpy as np
    import g1_common as gc
    msg, at = robot.latest()
    if msg is None or time.monotonic() - at > args.stale_ms / 1000 or robot.bad_crc or robot.damp_reason:
        raise RuntimeError("Invalid, stale or discontinuous LowState")
    st = gc.extract_state(msg)
    if (st.mode_machine != 5 or st.mode_pr != 0 or st.keys or
            not all(np.isfinite(v).all() for v in (st.q, st.dq, st.quat, st.gyro, st.temp)) or
            np.max(st.temp) > args.max_temp):
        raise RuntimeError("Check G1 model, PR mode, temperature and released remote buttons")


def authorize(robot, args, probe, query, confirm, *, service_query=None, release=None):
    def verify():
        reply = query()
        print(f"[handoff] CheckMode={reply!r}", flush=True)
        name = check_mode(reply, require_released=False)
        probe.inspect()
        if service_query is not None and probe.safety_candidate is not None:
            services = service_query()
            probe.approve_safety(services)
        probe.check()
        check_state(robot, args)
        return name

    name = verify()
    if name and (name != "ai" or release is None or not probe.approved_safety):
        raise RuntimeError(f"MotionSwitcher has not released mode {name!r}; keep read-only")
    prompt = ("Hoist bearing load, area clear, official debug verified. "
              "Type RELEASE to explicitly request the official motion-service release: "
              if name else "Hoist bearing load, area clear, debug/release verified. Type H1: ")
    if confirm(prompt) != ("RELEASE" if name else "H1"):
        raise RuntimeError("Operator cancelled handoff")
    current = verify()
    if current:
        if not name or current != name or release is None:
            raise RuntimeError("Motion mode changed while awaiting confirmation")
        # A single explicitly requested official release, then bounded read-only polling.
        code = release()
        if code != 0:
            raise RuntimeError(f"MotionSwitcher ReleaseMode failed: {code}")
        deadline = time.monotonic() + 6.0
        while current and time.monotonic() < deadline:
            time.sleep(.2)
            current = verify()
            if current and current != name:
                raise RuntimeError("Unexpected motion mode following ReleaseMode")
    if current:
        raise RuntimeError("MotionSwitcher did not confirm release before deadline")
    check_state(robot, args)
    probe.check()


def open_checked_writer(robot, args, probe, query, confirm, **options):
    authorize(robot, args, probe, query, confirm, **options)
    writer = DataWriter(probe.participant, probe.topic)
    probe.check(writer.guid)
    check_match(probe, writer)
    check_state(robot, args)
    return writer


def release_motion_mode():
    """Called once only after the operator explicitly confirms the official release."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    c = MotionSwitcherClient()
    c.SetTimeout(2.)
    c.Init()
    code, _ = c.ReleaseMode()
    return code


def read_firmware_fsm():
    """Read the G1 SDK's registered FSM queries. Values have no ownership semantics here."""
    from unitree_sdk2py.g1.loco.g1_loco_api import ROBOT_API_ID_LOCO_GET_FSM_ID, ROBOT_API_ID_LOCO_GET_FSM_MODE
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    client = LocoClient()
    client.SetTimeout(1.)
    client.Init()
    return {key: client._Call(api, "{}") for key, api in
            (("fsm_id", ROBOT_API_ID_LOCO_GET_FSM_ID), ("fsm_mode", ROBOT_API_ID_LOCO_GET_FSM_MODE))}


def read_service_status():
    """Read raw service supervisor states for diagnosis, independent of CheckMode."""
    from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient

    client = RobotStateClient()
    client.SetTimeout(2.)
    client.Init()
    code, services = client.ServiceList()
    return code, None if services is None else [
        {"name": service.name, "status": service.status, "protect": service.protect}
        for service in services
    ]
