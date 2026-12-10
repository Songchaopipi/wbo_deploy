#!/usr/bin/env python3
"""N1a scripted waist and arm routine with NWBO leg control on the 29-DoF G1.

The deployment actor receives the 51-dimensional upper-body preview and commands
12 leg targets. The 17 upper-body position targets come from the selected fixed
training routine. DDS I/O and operator interlocks are shared with walking.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "walking"))
from g1_walking_runner import (DAMP_KD, GAIT, N, Robot, Shaper, digest, gc,
                               tilt_rad, training_gains)

H2_COMBOS = {"interp": gc.combo_mask("L2", "up"),
             "policy": gc.combo_mask("R1", "A"),
             "damp": gc.combo_mask("L2", "B")}


def load_runtime(bundle: Path):
    spec = importlib.util.spec_from_file_location("upper_bundle_deploy", bundle / "deploy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.PolicyRuntime(bundle)
    if runtime.kind != "N1a" or runtime.group != "NWBO":
        raise ValueError("Expected an NWBO N1a bundle")
    if runtime.n_action != 12 or len(runtime.upper_ids) != 17 or runtime.meta["actor_width"] != 147:
        raise ValueError("Unexpected N1a actor/upper-body dimensions")
    return runtime, module.SensorPacket


class UpperRoutine:
    """Build one continuous finite trajectory, returning to the nominal pose."""

    def __init__(self, runtime, bundle, family, sample, warmup_s, return_s):
        if not math.isfinite(warmup_s) or warmup_s < 1.0:
            raise ValueError("Warmup must be at least one second")
        if not math.isfinite(return_s) or return_s < 2.0:
            raise ValueError("Return must be at least two seconds")
        if not math.isclose(runtime.dt, .02, abs_tol=1e-8):
            raise ValueError("Routine expects an actor control period of 20 ms")
        self.family = family
        self.sample = sample
        self.nominal = runtime.rest[runtime.upper_ids].copy()
        with np.load(bundle / "routines.npz", allow_pickle=False) as archive:
            samples = archive[family]
        if samples.ndim != 4 or samples.shape[2:] != (4, 17) or not 0 <= sample < samples.shape[1]:
            raise ValueError("Routines must have shape [time,sample,4,17]")
        path = samples[:, sample, 0].astype(np.float32)
        if len(path) != 1001 or not np.isfinite(path).all():
            raise ValueError("Expected 20 seconds of valid reference data")
        if not np.allclose(path[0], self.nominal, atol=2e-5, rtol=0):
            raise ValueError("Routine must start at the nominal upper-body pose")
        self.lookahead = np.round(np.arange(4) * .1 / runtime.dt).astype(int)
        # Verify the export uses those exact preview offsets (where available).
        for column, offset in enumerate(self.lookahead[1:], 1):
            if not np.allclose(samples[:-offset, sample, column], path[offset:],
                               atol=2e-5, rtol=0):
                raise ValueError("Exported preview and current-target time series differ")
        self.start = round(warmup_s / runtime.dt)
        self.return_start = self.start + len(path) - 1
        return_steps = round(return_s / runtime.dt)
        self.end = self.return_start + return_steps
        # The return matches the last sample's velocity and reaches the nominal
        # pose with zero speed. Avoid stepping abruptly back to frame zero.
        fraction = np.arange(1, return_steps + 1, dtype=np.float32) / return_steps
        ease = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
        initial_velocity = (path[-1] - path[-2]) / runtime.dt
        return_path = (path[-1] + (self.nominal - path[-1]) * ease[:, None]
                       + initial_velocity * (return_steps * runtime.dt)
                       * (fraction * (1 - fraction)**3)[:, None])
        return_path[-1] = self.nominal
        self.targets = np.concatenate(
            [np.repeat(self.nominal[None], self.start, axis=0), path, return_path], axis=0)
        bounds = runtime.model.jnt_range[np.asarray(runtime.joints)[runtime.upper_ids]]
        if (not np.isfinite(self.targets).all()
                or np.any(self.targets < bounds[:, 0] - 1e-5)
                or np.any(self.targets > bounds[:, 1] + 1e-5)):
            raise ValueError("Trajectory and return must lie within the exported joint limits")

    def at(self, step):
        indices = np.minimum(step + self.lookahead, self.end)
        frames = self.targets[indices]
        if step < self.start:
            phase = "warmup"
        elif step < self.return_start:
            phase = "routine"
        elif step < self.end:
            phase = "return"
        else:
            phase = "hold"
        return frames[0], frames[1:].reshape(51), phase


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, default=HERE / "policy")
    p.add_argument("--family", choices=("F0", "F1", "F2", "F3"), default="F1")
    p.add_argument("--sample", type=int, choices=range(4), default=0)
    p.add_argument("--warmup-s", type=float, default=4.0)
    p.add_argument("--return-s", type=float, default=3.0)
    p.add_argument("--domain", type=int, default=1)
    p.add_argument("--iface", default="lo")
    p.add_argument("--real-robot", action="store_true", help="required for DDS domain 0 on a physical NIC")
    p.add_argument("--read-only", action="store_true", help="Evaluate live state with outputs discarded")
    p.add_argument("--log-dir", type=Path, default=HERE / "logs")
    p.add_argument("--twist-file", default=None, help="simulation only: 'vx vy wz' read every policy step")
    p.add_argument("--max-vx", type=float, default=0.5)
    p.add_argument("--max-back-vx", type=float, default=0.0)
    p.add_argument("--max-vy", type=float, default=0.0)
    p.add_argument("--max-wz", type=float, default=0.0)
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
    a = p.parse_args()

    if a.domain == 0 and (not a.real_robot or a.iface == "lo" or not (Path("/sys/class/net") / a.iface).exists()):
        p.error("DDS domain 0 needs --real-robot and an existing physical --iface")
    if a.read_only and not a.real_robot:
        p.error("--read-only requires real robot feedback")
    if a.real_robot and a.domain != 0:
        p.error("--real-robot uses DDS domain 0")
    if not a.real_robot and not (1 <= a.domain <= 200 and a.iface == "lo"):
        p.error("Simulation requires a loopback interface and DDS domain 1..200")
    if a.twist_file and (a.real_robot or a.iface != "lo"):
        p.error("--twist-file is for loopback simulation only")
    # N1a hardware routines were evaluated in place or at 0.5 m/s along +x.
    if not (0 <= a.max_vx <= .5 and a.max_back_vx == a.max_vy == a.max_wz == 0.):
        p.error("The exported N1a routine runner uses forward velocity 0..0.5 m/s only")

    bundle = a.bundle.resolve(strict=True)
    runtime, SensorPacket = load_runtime(bundle)
    routine = UpperRoutine(runtime, bundle, a.family, a.sample, a.warmup_s, a.return_s)
    kp, kd, limit = training_gains(runtime)
    rest = runtime.rest.astype(float)
    files = {f: digest(bundle / f) for f in ("actor.onnx", "nwbo.onnx", "controller.json", "deploy.py", "scene.mjb", "routines.npz")}
    print(f"[bundle] {bundle}\n[bundle] checkpoint sha256 {runtime.meta['checkpoint_sha256']}", flush=True)
    for f, h in files.items():
        print(f"[bundle] {f:16s} {h}", flush=True)
    print("[gains] kp " + " ".join(f"{v:.1f}" for v in kp) + "\n[gains] kd " + " ".join(f"{v:.2f}" for v in kd), flush=True)

    gc.init_dds(a.domain, a.iface)
    robot = Robot(a, receive_only=True, combos=H2_COMBOS)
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
            last_tick = None
            runtime.reset()
            for _ in range(100):
                current, received = robot.latest()
                if current is None or time.monotonic() - received > a.stale_ms / 1000:
                    raise SystemExit("Stale LowState during read-only H2 evaluation")
                st = gc.extract_state(current)
                if st.tick == last_tick or st.mode_machine != gc.MODE_MACHINE_FULL or robot.damp_reason:
                    raise SystemExit("Invalid LowState during read-only H2 evaluation")
                last_tick = st.tick
                target, preview, _ = routine.at(runtime.step_index)
                result = runtime.control(SensorPacket(st.quat, st.gyro, st.q, st.dq),
                                         np.zeros(3), GAIT, target, preview)
                if not np.isfinite(result.target_rad).all() or not np.isfinite(result.action).all():
                    raise SystemExit("Non-finite H2 inference")
                time.sleep(runtime.dt)
            print(f"[read-only] {a.family} sample {a.sample}: 100 fresh frames evaluated, outputs discarded", flush=True)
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
            robot.combo = gc.ComboDebounce(H2_COMBOS)
        threading.Thread(target=robot.pub.monitor, daemon=True).start()
    else:
        robot.open_publisher()

    state = {"name": "PASSIVE", "t": time.monotonic()}
    interp = {}
    shaper = Shaper(a)
    log = {k: [] for k in ("t", "wall_time", "lowstate_tick", "state", "q", "dq", "tau_est", "temperature", "acc", "quat", "gyro", "twist", "action", "target", "heading", "reference_heading",
                             "upper_target", "upper_preview", "routine_phase", "routine_step")}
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
                        print("[REFUSED] R1+A: " + "; ".join(why), flush=True)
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
            action = np.full(runtime.n_action, np.nan, np.float32)
            upper_target = np.full(17, np.nan, np.float32)
            upper_preview = np.full(51, np.nan, np.float32)
            routine_phase = "inactive"
            routine_step = -1
            reference_heading = np.nan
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
                routine_step = runtime.step_index
                upper_target, upper_preview, routine_phase = routine.at(routine_step)
                out = runtime.control(packet, twist, GAIT, upper_target, upper_preview)
                reference_heading = runtime.reference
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
            log["wall_time"].append(time.time())
            log["lowstate_tick"].append(st.tick)
            log["tau_est"].append(st.tau.copy())
            log["temperature"].append(st.temp.copy())
            log["acc"].append(st.acc.copy())
            log["state"].append(["PASSIVE", "INTERP", "HOLD", "POLICY", "DAMP"].index(name))
            for k, v in (("q", st.q), ("dq", st.dq), ("quat", st.quat), ("gyro", st.gyro), ("twist", twist),
                         ("action", action), ("target", robot.cmd[0] if robot.cmd[0] is not None else st.q)):
                log[k].append(np.asarray(v, np.float32))
            log["heading"].append(heading)
            log["reference_heading"].append(reference_heading)
            log["upper_target"].append(upper_target.copy())
            log["upper_preview"].append(upper_preview.copy())
            log["routine_phase"].append(routine_phase)
            log["routine_step"].append(routine_step)
            if now - last_print > 1.0:
                last_print = now
                print(f"[{name:7s}] tilt {math.degrees(tilt_rad(st.quat)):5.1f} deg  cmd vx {twist[0]:+.2f} vy {twist[1]:+.2f} "
                      f"wz {twist[2]:+.2f}  max|dq| {np.abs(st.dq).max():5.2f}  temp {temp:3.0f} C  phase={routine_phase}", flush=True)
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
        robot.stop.wait(1.0)
        robot.stop.set()
        cmd_thread.join(timeout=1.0)
        out = a.log_dir / f"upper_{a.family}_{stamp}.npz"
        np.savez_compressed(out, **{k: np.asarray(v) for k, v in log.items()},
                            bundle=str(bundle), files=json.dumps(files), args=json.dumps(vars(a), default=str),
                            family=a.family, sample=a.sample)
        print(f"[exit] log {out}; ownership_error={robot.ownership_error}", flush=True)
        if robot.ownership_error:
            raise SystemExit("Conflicting or unverified publisher: transmission stopped; keep hoist supporting G1")


if __name__ == "__main__":
    main()
