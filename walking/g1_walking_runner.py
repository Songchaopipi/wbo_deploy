#!/usr/bin/env python3
"""NWBO velocity-command walking (N0) on the Unitree G1 29-DoF over DDS: real robot or DDS simulator.

The policy step is the walking bundle's own ``deploy.py`` (``PolicyRuntime.control``), the adapter that
passed the 200-frame observation/action/target parity check against the training simulator. This file adds
only robot I/O, the operator state machine, command shaping and safety stops.

  # DDS simulator (domain 1..200, loopback):
  python hw/real/g1_walking_runner.py --bundle <H1 deploy dir> --domain 1 --iface lo --twist-file /tmp/twist
  # Real robot (hoist + remote held by a second person, L2+B ready):
  python hw/real/g1_walking_runner.py --bundle <H1 deploy dir> --domain 0 --iface <nic> --real-robot

Remote (combos debounced; a combo held at program start never fires until released):
  PASSIVE  kp=0, kd=3 on all 29 joints
  --[L2+up]--> INTERP  cosine blend measured q -> bundle default_q over --interp-s, training PD gains
  ----------> HOLD     training PD gains at default_q (the hoist carries the robot)
  --[R2+A]--> POLICY   only after HOLD >= --hold-min-s with tilt < --start-max-tilt-deg and max|dq| < --start-max-dq;
                       training PD gains; command from the sticks: left stick up/down = vx, left stick left/right = vy,
                       right stick left/right = wz (all clipped to --max-* and rate limited); release = stand in place
  POLICY --[L2+up]--> INTERP back to default_q (hoist must carry the robot)
  any state --[L2+B]--> DAMP  kp=0, kd=3 until the program exits
Safety -> DAMP: stale lowstate (> --stale-ms), tilt > --max-tilt-deg, |dq| > --max-dq, non-finite state/action,
motor temperature > --max-temp, policy overruns, mode_machine change, exceptions and signals (1 s of damping
commands are sent before exit).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import signal
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

DEPLOY_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY_SCRIPTS))
import g1_common as gc  # noqa: E402

N = gc.NUM_JOINTS
DAMP_KD = 3.0
# INTERP/HOLD use the policy's own training PD gains: the SuperMimic stand gains (arm kd 10) made the light
# wrist and shoulder joints oscillate at ~19 rad/s in the 5 ms DDS simulator, and one gain set avoids a jump
# when the policy starts.
COMBOS = {"interp": gc.combo_mask("L2", "up"), "policy": gc.combo_mask("R2", "A"), "damp": gc.combo_mask("L2", "B")}
GAIT = np.array([0.8, 0.75], np.float32)  # period s, torso height m: the value of every deployment check


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_runtime(bundle: Path):
    spec = importlib.util.spec_from_file_location("walking_bundle_deploy", bundle / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.PolicyRuntime(bundle)
    if runtime.kind != "N0":
        raise SystemExit(f"Only the N0 velocity-command bundle is supported, got {runtime.kind}")
    return runtime, module.SensorPacket


def training_gains(runtime):
    """Per-joint position-actuator kp/kd and torque limits of the bundle's training scene (joint order)."""
    m = runtime.model
    a = np.asarray(runtime.actuators)
    kp = m.actuator_gainprm[a, 0].astype(float)
    kd = -m.actuator_biasprm[a, 2].astype(float)
    if not np.allclose(-m.actuator_biasprm[a, 1], kp) or np.any(kp <= 0) or np.any(kd < 0):
        raise SystemExit("The bundle scene does not use plain position actuators")
    limit = np.where(m.actuator_forcelimited[a].astype(bool), m.actuator_forcerange[a, 1], np.inf).astype(float)
    return kp, kd, limit


def sticks(wireless_remote):
    raw = bytes(int(b) & 0xFF for b in wireless_remote)
    lx, rx, ry = struct.unpack("<3f", raw[4:16])
    ly = struct.unpack("<f", raw[20:24])[0]
    return lx, ly, rx, ry


def tilt_rad(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    gz = 1.0 - 2.0 * (x * x + y * y)  # z of the world z axis in the body frame
    return math.acos(max(-1.0, min(1.0, gz)))


class Robot:
    """DDS I/O: latest lowstate, debounced buttons and a 500 Hz rt/lowcmd thread."""

    def __init__(self, args, *, receive_only=False, combos=None):
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        self.args = args
        self.crc = CRC()
        self.lock = threading.Lock()
        self.msg, self.msg_t, self.n_msg = None, 0.0, 0
        self.combo = gc.ComboDebounce(combos if combos is not None else dict(COMBOS, policy=gc.combo_mask("R1", "A")))
        self.bad_crc = 0
        self.ownership_error = None
        self.events: list[str] = []
        self.mm_latched = None
        self.damp_reason = None
        self.cmd = (None, np.zeros(N), np.full(N, DAMP_KD))  # q (None = measured), kp, kd
        self.lowcmd = unitree_hg_msg_dds__LowCmd_()
        self.lowcmd.mode_pr = 0
        for i in range(gc.NUM_MOTORS_HG):
            c = self.lowcmd.motor_cmd[i]
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = (1 if i < N else 0), 0.0, 0.0, 0.0, 0.0, 0.0
        self.write_fail = 0
        self.stop = threading.Event()
        self.pub = None
        if not receive_only:
            self.open_publisher()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 0)

    def open_publisher(self):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()

    def _on_state(self, msg):
        t = time.monotonic()
        if self.args.domain == 0 and msg.crc != self.crc.Crc(msg):
            self.bad_crc += 1
            return
        keys = gc.remote_keys(msg.wireless_remote)
        with self.lock:
            if self.args.domain == 0 and self.msg is not None and msg.tick == self.msg.tick:
                return
            fired = self.combo.update(keys, t)
            self.msg, self.msg_t = msg, t
            self.n_msg += 1
            mm = int(msg.mode_machine)
            if self.mm_latched is None:
                self.mm_latched = mm
            elif mm != self.mm_latched:
                self.damp_reason = self.damp_reason or f"mode_machine changed {self.mm_latched} -> {mm}"
            self.events.extend(fired)

    def latest(self):
        with self.lock:
            return self.msg, self.msg_t

    def take_events(self):
        with self.lock:
            ev, self.events = self.events, []
            return ev

    def request_damp(self, reason):
        with self.lock:
            if self.damp_reason is None:
                self.damp_reason = reason

    def set_cmd(self, q, kp, kd):
        with self.lock:
            self.cmd = (None if q is None else np.array(q, float), np.array(kp, float), np.array(kd, float))

    def send(self) -> bool:
        with self.lock:
            q, kp, kd = self.cmd
            msg, damp = self.msg, self.damp_reason is not None
            mm = self.mm_latched
        if damp or q is None:
            q = np.zeros(N) if msg is None else np.fromiter((msg.motor_state[i].q for i in range(N)), float, N)
        if damp:
            kp, kd = np.zeros(N), np.full(N, DAMP_KD)
        m = self.lowcmd
        m.mode_machine = mm if mm is not None else 0
        for i in range(N):
            c = m.motor_cmd[i]
            c.q, c.dq, c.tau, c.kp, c.kd = float(q[i]), 0.0, 0.0, float(kp[i]), float(kd[i])
        m.crc = self.crc.Crc(m)
        try:
            ok = bool(self.pub.Write(m))
        except Exception:  # noqa: BLE001
            ok = False
        self.write_fail = 0 if ok else self.write_fail + 1
        return ok

    def command_loop(self, active):
        period, nxt = 0.002, time.perf_counter()
        while not self.stop.is_set():
            _, t = self.latest()
            if active() and t and time.monotonic() - t > self.args.stale_ms / 1000:
                self.request_damp(f"lowstate stale for {1000 * (time.monotonic() - t):.0f} ms")
            if hasattr(self, "owner_checked_at") and time.monotonic() - self.owner_checked_at > .2:
                age_ms = (time.monotonic() - self.owner_checked_at) * 1000
                stage = getattr(self, "owner_check_stage", "startup")
                self.ownership_error = f"DDS ownership monitor stale ({age_ms:.0f} ms, {stage})"
                self.stop.set()
                break
            if self.stop.is_set():
                break
            self.send()
            if self.write_fail >= 50:
                self.request_damp("50 consecutive failed rt/lowcmd writes")
            nxt += period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.perf_counter()


class Shaper:
    """Stick -> twist with deadband, clipping and acceleration limits."""

    def __init__(self, args):
        self.a = args
        self.twist = np.zeros(3)

    def target(self, msg):
        a = self.a
        if a.twist_file:
            try:
                vals = [float(v) for v in Path(a.twist_file).read_text().split()[:3]]
                goal = np.array(vals + [0.0] * (3 - len(vals)))
            except (FileNotFoundError, ValueError):
                goal = np.zeros(3)
        else:
            lx, ly, rx, _ = sticks(msg.wireless_remote)
            dead = lambda v: 0.0 if abs(v) < a.deadband else (v - math.copysign(a.deadband, v)) / (1 - a.deadband)
            vx = dead(ly)
            goal = np.array([vx * (a.max_vx if vx >= 0 else a.max_back_vx), -dead(lx) * a.max_vy, -dead(rx) * a.max_wz])
        return np.clip(goal, [-a.max_back_vx, -a.max_vy, -a.max_wz], [a.max_vx, a.max_vy, a.max_wz])

    def step(self, msg, dt):
        goal = self.target(msg)
        rate = np.array([self.a.lin_acc, self.a.lin_acc, self.a.yaw_acc]) * dt
        self.twist += np.clip(goal - self.twist, -rate, rate)
        return self.twist.astype(np.float32)

    def reset(self):
        self.twist[:] = 0.0


def shadow_policy(robot, runtime, packet_type, stale_ms):
    runtime.reset()
    last_tick = None
    for _ in range(100):
        msg, received = robot.latest()
        if msg is None or (time.monotonic() - received) * 1000 > stale_ms:
            raise SystemExit("Stale LowState during read-only policy evaluation")
        st = gc.extract_state(msg)
        if st.tick == last_tick or st.mode_machine != gc.MODE_MACHINE_FULL or robot.damp_reason:
            raise SystemExit("Invalid or repeated LowState during read-only policy evaluation")
        last_tick = st.tick
        result = runtime.control(packet_type(st.quat, st.gyro, st.q, st.dq), np.zeros(3), GAIT)
        if not np.isfinite(result.target_rad).all() or not np.isfinite(result.action).all():
            raise SystemExit("Non-finite policy output during read-only evaluation")
        time.sleep(runtime.dt)
    print("[read-only] 100 fresh state frames evaluated, outputs discarded", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--domain", type=int, default=1)
    p.add_argument("--iface", default="lo")
    p.add_argument("--real-robot", action="store_true", help="required for DDS domain 0 on a physical NIC")
    p.add_argument("--log-dir", type=Path, default=DEPLOY_SCRIPTS / "logs")
    p.add_argument("--twist-file", default=None, help="simulation only: 'vx vy wz' read every policy step")
    p.add_argument("--max-vx", type=float, default=0.6)
    p.add_argument("--max-back-vx", type=float, default=0.3)
    p.add_argument("--max-vy", type=float, default=0.3)
    p.add_argument("--max-wz", type=float, default=0.6)
    p.add_argument("--lin-acc", type=float, default=0.5, help="m/s^2 command rate limit")
    p.add_argument("--yaw-acc", type=float, default=1.0, help="rad/s^2 command rate limit")
    p.add_argument("--deadband", type=float, default=0.1)
    p.add_argument("--interp-s", type=float, default=2.0)
    p.add_argument("--hold-min-s", type=float, default=1.0)
    p.add_argument("--start-max-tilt-deg", type=float, default=10.0)
    p.add_argument("--start-max-dq", type=float, default=1.0)
    p.add_argument("--max-tilt-deg", type=float, default=45.0)
    p.add_argument("--max-hold-tilt-deg", type=float, default=30.0)
    p.add_argument("--max-dq", type=float, default=25.0)
    p.add_argument("--max-temp", type=float, default=80.0)
    p.add_argument("--stale-ms", type=float, default=50.0)
    p.add_argument("--torque-frac", type=float, default=1.0, help="PD target clamp: |kp (q* - q)| <= frac * limit")
    p.add_argument("--exit-after-s", type=float, default=0.0, help="simulation tests: stop after this many seconds")
    p.add_argument("--read-only", action="store_true", help="Test policy on live state without a motor publisher")
    a = p.parse_args()
    if a.read_only and not a.real_robot:
        p.error("--read-only requires the hardware state input")

    if a.domain == 0 and (not a.real_robot or a.iface == "lo" or not (Path("/sys/class/net") / a.iface).exists()):
        p.error("DDS domain 0 needs --real-robot and an existing physical --iface")
    if a.real_robot and a.domain != 0:
        p.error("--real-robot uses DDS domain 0")
    if a.real_robot and a.twist_file:
        p.error("--twist-file is for simulation only")

    bundle = a.bundle.resolve(strict=True)
    runtime, SensorPacket = load_runtime(bundle)
    kp, kd, limit = training_gains(runtime)
    rest = runtime.rest.astype(float)
    files = {f: digest(bundle / f) for f in ("actor.onnx", "nwbo.onnx", "controller.json", "deploy.py", "scene.mjb")}
    print(f"[bundle] {bundle}\n[bundle] checkpoint sha256 {runtime.meta['checkpoint_sha256']}", flush=True)
    for f, h in files.items():
        print(f"[bundle] {f:16s} {h}", flush=True)
    print("[gains] kp " + " ".join(f"{v:.1f}" for v in kp) + "\n[gains] kd " + " ".join(f"{v:.2f}" for v in kd), flush=True)

    gc.init_dds(a.domain, a.iface)
    robot = Robot(a, receive_only=True, combos=COMBOS)
    t_wait = time.monotonic()
    while robot.latest()[0] is None:
        if time.monotonic() - t_wait > 3.0:
            raise SystemExit("No rt/lowstate within 3 s (network interface / DDS domain / robot power?)")
        time.sleep(0.01)
    msg, _ = robot.latest()
    print(f"[startup] lowstate ok: mode_machine={int(msg.mode_machine)} tick={int(msg.tick)}", flush=True)
    if a.real_robot:
        if int(msg.mode_machine) != gc.MODE_MACHINE_FULL:
            raise SystemExit(f"mode_machine={int(msg.mode_machine)}: this runner needs the full 29-DoF G1 (5)")
        import handoff
        if not a.read_only:
            lock_fd = handoff.instance_lock()
        probe = handoff.Discovery(a.domain)
        time.sleep(3)
        print(f"[probe] {probe.inspect()} CheckMode={gc.check_motion_mode()!r}", flush=True)
        if a.read_only:
            print(f"[probe] ServiceList={handoff.read_service_status()!r}", flush=True)
            print(f"[probe] G1 loco FSM={handoff.read_firmware_fsm()!r}", flush=True)
            shadow_policy(robot, runtime, SensorPacket, a.stale_ms)
            print(f"[probe] {probe.inspect()} firmware_debug_ownership=unverified", flush=True)
            return
        try:
            writer = handoff.open_checked_writer(
                robot, a, probe, gc.check_motion_mode, input,
                service_query=handoff.read_service_status, release=handoff.release_motion_mode)
        except RuntimeError as error:
            raise SystemExit(f"[handoff blocked] {error}") from None
        robot.pub = handoff.GuardedWriter(robot, probe, writer)
        with robot.lock:
            robot.events.clear()
            robot.combo = gc.ComboDebounce(COMBOS)
        threading.Thread(target=robot.pub.monitor, daemon=True).start()
    else:
        robot.open_publisher()

    state = {"name": "PASSIVE", "t": time.monotonic()}
    interp = {}
    shaper = Shaper(a)
    log = {k: [] for k in ("t", "state", "q", "dq", "quat", "gyro", "twist", "action", "target", "heading")}
    a.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    def enter(name):
        state["name"], state["t"] = name, time.monotonic()
        print(f"[{time.strftime('%H:%M:%S')}] state -> {name}", flush=True)

    cmd_thread = threading.Thread(target=robot.command_loop, args=(lambda: state["name"] != "PASSIVE",), daemon=True)
    cmd_thread.start()

    def on_signal(signum, _frame):
        robot.request_damp(f"signal {signum}")
        state["exit"] = True

    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        signal.signal(s, on_signal)

    dt = runtime.dt
    nxt, overruns, last_print, t_start = time.perf_counter(), 0, 0.0, time.monotonic()
    try:
        while not state.get("exit"):
            if robot.ownership_error:
                raise RuntimeError(robot.ownership_error)
            msg, _ = robot.latest()
            st = gc.extract_state(msg)
            now = time.monotonic()
            if robot.damp_reason and state["name"] != "DAMP":
                print(f"[SAFETY] DAMP: {robot.damp_reason}", flush=True)
                enter("DAMP")
            for ev in robot.take_events():
                if ev == "damp" and state["name"] != "DAMP":
                    robot.request_damp("operator L2+B")
                elif ev == "interp" and state["name"] in ("PASSIVE", "POLICY"):
                    start = st.q.copy() if state["name"] == "PASSIVE" else robot.cmd[0]
                    interp.update(q0=np.array(start if start is not None else st.q, float))
                    enter("INTERP")
                elif ev == "policy" and state["name"] == "HOLD":
                    why = []
                    if now - state["t"] < a.hold_min_s:
                        why.append(f"HOLD for {now - state['t']:.1f} s < {a.hold_min_s}")
                    if math.degrees(tilt_rad(st.quat)) > a.start_max_tilt_deg:
                        why.append(f"tilt {math.degrees(tilt_rad(st.quat)):.1f} deg")
                    if np.abs(st.dq).max() > a.start_max_dq:
                        why.append(f"max|dq| {np.abs(st.dq).max():.2f}")
                    if why:
                        print("[REFUSED] R2+A: " + "; ".join(why), flush=True)
                    else:
                        runtime.reset()
                        shaper.reset()
                        enter("POLICY")
            temp = float(np.max(st.temp)) if st.temp.size else 0.0
            if state["name"] != "PASSIVE" and temp > a.max_temp:
                robot.request_damp(f"motor temperature {temp:.0f} C")
            if not (np.isfinite(st.q).all() and np.isfinite(st.dq).all() and np.isfinite(st.quat).all()):
                robot.request_damp("non-finite lowstate")

            name = state["name"]
            twist = np.zeros(3, np.float32)
            action = np.full(N, np.nan, np.float32)
            heading = np.nan
            if name == "PASSIVE":
                robot.set_cmd(None, np.zeros(N), np.full(N, DAMP_KD))
            elif name == "INTERP":
                s = min(1.0, (now - state["t"]) / a.interp_s)
                w = 0.5 - 0.5 * math.cos(math.pi * s)
                robot.set_cmd(interp["q0"] + w * (rest - interp["q0"]), kp, kd)
                if s >= 1.0:
                    enter("HOLD")
            elif name == "HOLD":
                robot.set_cmd(rest, kp, kd)
            elif name == "POLICY":
                twist = shaper.step(msg, dt)
                packet = SensorPacket(st.quat.astype(np.float64), st.gyro.astype(np.float32),
                                      st.q.astype(np.float32), st.dq.astype(np.float32))
                out = runtime.control(packet, twist, GAIT)
                action, heading = out.action, out.whole_body_heading
                if not np.isfinite(out.target_rad).all():
                    robot.request_damp("non-finite policy target")
                else:
                    span = a.torque_frac * limit / kp
                    target = np.clip(out.target_rad, st.q - span, st.q + span)
                    robot.set_cmd(target, kp, kd)
            if name in ("INTERP", "HOLD") and math.degrees(tilt_rad(st.quat)) > a.max_hold_tilt_deg:
                robot.request_damp(f"tilt {math.degrees(tilt_rad(st.quat)):.0f} deg in {name}")
            if name == "POLICY":
                if math.degrees(tilt_rad(st.quat)) > a.max_tilt_deg:
                    robot.request_damp(f"tilt {math.degrees(tilt_rad(st.quat)):.0f} deg")
                if np.abs(st.dq).max() > a.max_dq:
                    robot.request_damp(f"joint {int(np.abs(st.dq).argmax())} |dq| {np.abs(st.dq).max():.1f} rad/s")

            log["t"].append(now)
            log["state"].append(["PASSIVE", "INTERP", "HOLD", "POLICY", "DAMP"].index(name))
            for k, v in (("q", st.q), ("dq", st.dq), ("quat", st.quat), ("gyro", st.gyro), ("twist", twist),
                         ("action", action), ("target", robot.cmd[0] if robot.cmd[0] is not None else st.q)):
                log[k].append(np.asarray(v, np.float32))
            log["heading"].append(heading)
            if now - last_print > 1.0:
                last_print = now
                print(f"[{name:7s}] tilt {math.degrees(tilt_rad(st.quat)):5.1f} deg  cmd vx {twist[0]:+.2f} vy {twist[1]:+.2f} "
                      f"wz {twist[2]:+.2f}  max|dq| {np.abs(st.dq).max():5.2f}  temp {temp:3.0f} C", flush=True)
            if a.exit_after_s and now - t_start > a.exit_after_s:
                break

            nxt += dt
            delay = nxt - time.perf_counter()
            if delay > 0:
                overruns = 0
                time.sleep(delay)
            else:
                overruns += 1
                nxt = time.perf_counter()
                if state["name"] == "POLICY" and overruns >= 3:
                    robot.request_damp(f"policy loop overran {overruns} cycles")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        robot.request_damp("exception")
    finally:
        robot.request_damp(robot.damp_reason or "exit")
        robot.stop.wait(1.0)  # allow fault damping only while ownership is retained
        robot.stop.set()
        cmd_thread.join(timeout=1.0)
        out = a.log_dir / f"walking_{stamp}.npz"
        np.savez_compressed(out, **{k: np.asarray(v) for k, v in log.items()},
                            bundle=str(bundle), files=json.dumps(files), args=json.dumps(vars(a), default=str))
        print(f"[exit] log {out}; ownership_error={robot.ownership_error}", flush=True)
        if robot.ownership_error:
            raise SystemExit("Conflicting or unverified publisher: transmission stopped; keep hoist supporting G1")


if __name__ == "__main__":
    main()
