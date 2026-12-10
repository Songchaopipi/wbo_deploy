"""Run H2 through the Unitree SDK and official G1 MuJoCo model on loopback."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
WALKING = HERE.parent / "walking"


def terminate(process, sig=signal.SIGTERM):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["F0", "F1", "F2", "F3"], required=True)
    p.add_argument("--vx", type=float, default=0.)
    p.add_argument("--domain", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.domain <= 200:
        p.error("Use a nonzero isolated loopback domain")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    band, buttons, twist = (out / name for name in ("band", "buttons", "twist"))
    band.write_text("on")
    buttons.write_text("")
    twist.write_text("0 0 0")
    env = dict(os.environ, G1_DEPLOY_HOME=str(WALKING/"vendor"), MUJOCO_GL="egl",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sim_cmd = [sys.executable, str(WALKING/"sim_g1_mujoco.py"), "--domain", str(args.domain),
               "--iface", "lo", "--band-file", str(band), "--buttons-file", str(buttons),
               "--log", str(out/"sim.npz"), "--status-every", "5"]
    runner_cmd = [sys.executable, str(HERE/"g1_upper_runner.py"), "--bundle", str(HERE/"policy"),
                  "--domain", str(args.domain), "--iface", "lo", "--twist-file", str(twist),
                  "--log-dir", str(out), "--family", args.family, "--sample", "0",
                  "--warmup-s", "4", "--return-s", "3", "--exit-after-s", "60"]
    runner = None
    with (out/"sim.log").open("w") as log_sim, (out/"runner.log").open("w") as log_run:
        sim = subprocess.Popen(sim_cmd, env=env, stdout=log_sim, stderr=subprocess.STDOUT)
        try:
            time.sleep(3.)
            runner = subprocess.Popen(runner_cmd, env=env, stdout=log_run, stderr=subprocess.STDOUT)
            time.sleep(3.)
            start = time.monotonic()
            schedule = [(0., "", True, 0.), (2., "L2+up", True, 0.), (2.5, "", True, 0.),
                        (6., "R1+A", True, 0.), (6.5, "", True, 0.), (8.5, "", False, 0.),
                        (9., "", False, args.vx), (34., "", False, 0.), (38., "", False, 0.)]
            for at, keys, band_on, vx in schedule:
                while time.monotonic() - start < at:
                    if runner.poll() is not None or sim.poll() is not None:
                        raise RuntimeError("Process ended during the planned trial")
                    time.sleep(.025)
                buttons.write_text(keys)
                twist.write_text(f"{vx} 0 0")
                if not band_on and band.exists():
                    band.unlink()
            end = time.monotonic()
        finally:
            if runner is not None:
                terminate(runner, signal.SIGINT)
            time.sleep(.3)
            terminate(sim)
    with np.load(out/"sim.npz") as d:
        valid = (~d["band"].astype(bool)) & (d["wall"] >= start+8.5) & (d["wall"] < end)
        z = d["pelvis_z"][valid]
        tilt = np.degrees(np.arccos(np.clip(d["up_z"][valid], -1, 1)))
        dx = float(d["pelvis_x"][valid][-1] - d["pelvis_x"][valid][0])
        dy = float(d["pelvis_y"][valid][-1] - d["pelvis_y"][valid][0])
    trial_files = [f for f in out.glob("*.npz") if f.name != "sim.npz"]
    if len(trial_files) != 1:
        raise ValueError("Expected one controller telemetry archive")
    with np.load(trial_files[0]) as d:
        s = d["state"]
        active = s == 3
        ids = json.loads((HERE/"policy/controller.json").read_text())["upper_joint_indices"]
        actual = float(np.ptp(d["q"][active][:, ids], axis=0).max())
        target = float(np.ptp(d["target"][active][:, ids], axis=0).max())
        result = dict(family=args.family, vx=args.vx, active_samples=int(valid.sum()),
                      min_pelvis_z_m=float(z.min()), final_pelvis_z_m=float(z[-1]),
                      max_tilt_deg=float(tilt.max()), dx_m=dx, dy_m=dy,
                      actual_upper_excursion_rad=actual, target_upper_excursion_rad=target,
                      controller_policy_samples=int(active.sum()),
                      controller_damped_during_trial=bool(np.any((s==4)&(d["t"]<end))),
                      controller_log=trial_files[0].name)
        if "routine_phase" in d:
            result["routine_phases"] = np.unique(d["routine_phase"]).tolist()
    result["passed"] = (result["active_samples"]>1000 and result["min_pelvis_z_m"]>.5
                        and not result["controller_damped_during_trial"]
                        and result["controller_policy_samples"]>=1250
                        and (args.family=="F0" or actual>.15)
                        and (args.vx==0 or dx>2))
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
