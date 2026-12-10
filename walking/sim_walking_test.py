#!/usr/bin/env python3
"""End-to-end DDS test of g1_walking_runner.py against Unitree's MuJoCo G1 (official MJCF, not the training scene).

Operator script: band on -> L2+up (stand) -> R2+A (policy) -> band off -> walk/turn/side-step commands -> stop.
Pass: only the scripted final DAMP, pelvis height stays > 0.5 m after the band is released, the robot moves forward when asked.
  python hw/real/sim_walking_test.py --bundle <H1 deploy dir> [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE / "sim_g1_mujoco.py"
UNITREE_HOME = str(HERE / "vendor")
# (time s, buttons, twist "vx vy wz", band on)
SCRIPT = [
    (0.0, "", "0 0 0", True), (3.0, "L2+up", "0 0 0", True), (3.4, "", "0 0 0", True),
    (7.0, "R2+A", "0 0 0", True), (7.4, "", "0 0 0", True), (9.0, "", "0 0 0", False),
    (13.0, "", "0.5 0 0", False), (25.0, "", "0.5 0 0.4", False), (33.0, "", "0 0 0.5", False),
    (39.0, "", "0 0.25 0", False), (45.0, "", "0 0 0", False), (52.0, "L2+B", "0 0 0", False), (52.5, "", "0 0 0", False), (53.0, None, None, False),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "logs/sim_test")
    p.add_argument("--domain", type=int, default=37)
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args()
    if not 1 <= a.domain <= 200:
        p.error("simulation requires domain 1..200")
    a.out.mkdir(parents=True, exist_ok=True)
    band, buttons, twist = a.out / "band", a.out / "buttons", a.out / "twist"
    for f in (buttons, twist):
        f.write_text("")
    band.write_text("on")
    env = dict(os.environ, G1_DEPLOY_HOME=UNITREE_HOME, MUJOCO_GL="egl")
    sim = subprocess.Popen([a.python, str(SIM), "--domain", str(a.domain), "--iface", "lo", "--band-file", str(band),
                            "--buttons-file", str(buttons), "--log", str(a.out / "sim.npz"), "--status-every", "5"],
                           env=env, stdout=open(a.out / "sim.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(4.0)
    runner = subprocess.Popen([a.python, str(HERE / "g1_walking_runner.py"), "--bundle", str(a.bundle), "--domain",
                               str(a.domain), "--iface", "lo", "--twist-file", str(twist), "--log-dir", str(a.out),
                               "--exit-after-s", "60"], env=env, stdout=open(a.out / "runner.log", "w"),
                              stderr=subprocess.STDOUT)
    time.sleep(4.0)
    t0 = time.monotonic()
    try:
        for when, keys, cmd, band_on in SCRIPT:
            while time.monotonic() - t0 < when:
                time.sleep(0.02)
            if keys is None:
                break
            buttons.write_text(keys)
            twist.write_text(cmd)
            if band_on:
                band.write_text("on")
            elif band.exists():
                band.unlink()
    finally:
        trial_end = min(time.monotonic(), t0 + 52.0)
        runner.send_signal(2)
        try:
            runner.wait(timeout=10)
        except subprocess.TimeoutExpired:
            runner.kill()
        time.sleep(1.5)
        sim.terminate()
        sim.wait(timeout=10)
    log = (a.out / "runner.log").read_text()
    d = np.load(a.out / "sim.npz")
    # Exclude the intentional damping shutdown. Measure only unsupported policy execution.
    active = (~d["band"].astype(bool)) & (d["wall"] >= t0 + 9.) & (d["wall"] < trial_end)
    straight = (d["wall"] >= t0 + 13.) & (d["wall"] < t0 + 25.)
    if np.count_nonzero(active) < 100 or np.count_nonzero(straight) < 100:
        raise RuntimeError("Insufficient simulation samples")
    states = [line for line in log.splitlines() if "state ->" in line or "SAFETY" in line or "REFUSED" in line]
    dx = d["pelvis_x"][straight][-1] - d["pelvis_x"][straight][0]
    dy = d["pelvis_y"][straight][-1] - d["pelvis_y"][straight][0]
    summary = {
        "states": states,
        "active_min_z_m": float(d["pelvis_z"][active].min()),
        "active_final_z_m": float(d["pelvis_z"][active][-1]),
        "active_max_tilt_deg": float(np.degrees(np.arccos(np.clip(d["up_z"][active], -1, 1))).max()),
        "straight_distance_m": float(np.hypot(dx, dy)),
        "active_samples": int(active.sum()),
    }
    summary["passed"] = (
        [line.split("state -> ")[1] for line in states if "state -> " in line] == ["INTERP", "HOLD", "POLICY", "DAMP"]
        and "[SAFETY] DAMP: operator L2+B" in log and log.count("[SAFETY]") == 1 and "REFUSED" not in log
        and runner.returncode == 0 and summary["active_min_z_m"] > 0.5
        and summary["straight_distance_m"] > 1.0
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
