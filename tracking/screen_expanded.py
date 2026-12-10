"""Evaluate the frozen high-dynamics candidate library via the native controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
STAGING = ROOT / os.environ.get("NWBO_TRACKING_SCREENING_DIR","screening")


def passes_screening(row):
    return (int(row["exit_code"]) == 0 and row["reason"] == "completed_reference"
            and not row["faults"] and row["reference_completed"] in (True, "True")
            and float(row["max_forbidden_floor_count"]) == 0
            and math.isfinite(float(row["min_pelvis_height_m"]))
            and math.isfinite(float(row["peak_abs_roll_or_pitch_deg"])))


def audit(name, frames, result):
    lines = [line for line in result.stdout.splitlines() if line.startswith("Loopback simulation, logs: ")]
    row = dict(clip=name, exit_code=result.returncode, intended_frames=frames, reference_completed=False,
               observed_last_frame=-1, max_forbidden_floor_count=-1, max_arm_torso_count=-1,
               min_pelvis_height_m=float("nan"), peak_abs_roll_or_pitch_deg=float("nan"),
               physical_pass=False, reason="launcher_error", faults="", logs="")
    if not lines:
        row["faults"] = result.stderr[-400:]
        return row
    run = Path(lines[-1].split("logs: ",1)[1])
    row["logs"] = str(run.relative_to(ROOT))
    status_path = run / "measurement_end.json"
    if not status_path.is_file():
        row["reason"] = "missing_measurement_end"
        return row
    status = json.loads(status_path.read_text())
    row.update(reason=status["stop_reason"],faults=" | ".join(status["faults"]))
    if not (run/"plant.csv").is_file() or not (run/"controller.csv").is_file():
        row["reason"]="missing_telemetry"
        return row
    with (run/"plant.csv").open() as f:
        plant=list(csv.DictReader(f))
    with (run/"controller.csv").open() as f:
        controller=list(csv.DictReader(f))
    if not plant or not controller:
        row["reason"]="missing_telemetry"
        return row
    def values(key):
        return [float(item[key]) for item in plant]
    min_z=min(values("body_z_m"))
    tilt=max(max(abs(v) for v in values("roll_rad")),max(abs(v) for v in values("pitch_rad")))
    max_floor=max(values("forbidden_floor_count"))
    max_arm=max(values("arm_torso_count"))
    last=max(int(item["reference_frame"]) for item in controller)
    complete=last>=frames-1 and any(int(item["reference_finished"])==1 for item in controller)
    row.update(reference_completed=complete,observed_last_frame=last,
               max_forbidden_floor_count=int(max_floor),max_arm_torso_count=int(max_arm),
               min_pelvis_height_m=min_z,peak_abs_roll_or_pitch_deg=math.degrees(tilt))
    row["physical_pass"] = passes_screening(row)
    return row


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=8)
    parser.add_argument("--retry-infrastructure",action="store_true")
    parser.add_argument("--base-domain",type=int,default=120)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if not 1<=args.jobs<=8 or not 1<=args.base_domain<=201-args.jobs:
        parser.error("jobs must be 1 to 8")
    records=json.loads((STAGING/"policy/motions/motion_manifest.json").read_text())["clips"]
    env=os.environ.copy()
    env.update(NWBO_TRACKING_BUNDLE=str(STAGING/"policy"),
               NWBO_TRACKING_SCENES=str(STAGING/"scenes"),
               NWBO_TRACKING_LOGS=str(STAGING/"logs"),
               OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    domains=Queue()
    for offset in range(args.jobs):
        domains.put(args.base_domain+offset)

    def replay(record):
        domain=domains.get()
        clip=record["name"]
        try:
            result=subprocess.run([sys.executable,str(ROOT/"launch.py"),"sim","--clip",clip,
                                   "--headless","--domain",str(domain)],env=env,cwd=ROOT,
                                  capture_output=True,text=True)
            (STAGING/"commands"/f"{clip}.log").write_text(result.stdout+result.stderr)
            row=audit(clip,record["frames"],result)
            row.update(source_sha256=record["source_sha256"],reference_sha256=record["sha256"])
            return row
        finally:
            domains.put(domain)

    out=STAGING/"trials.csv"
    (STAGING/"commands").mkdir(exist_ok=True)
    if out.exists():
        with out.open() as f:
            old=list(csv.DictReader(f))
    else:
        old=[]
    latest={row["clip"]:row for row in old}
    done=set(latest)
    retryable={"missing_telemetry","launcher_error","missing_measurement_end","unexpected_process_exit"}
    retry={name for name,row in latest.items() if row["reason"] in retryable
           or "CRC/tick/freshness" in row["faults"]} if args.retry_infrastructure else set()
    remaining=[r for r in records if r["name"] not in done or r["name"] in retry]
    if args.limit is not None:
        remaining=remaining[:max(0,args.limit)]
    passes=sum(passes_screening(r) for r in latest.values())
    with out.open("a") as f, ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures=[executor.submit(replay,r) for r in remaining]
        writer=None
        for future in as_completed(futures):
            row=future.result()
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if not old:writer.writeheader()
            writer.writerow(row)
            f.flush()
            passes+=row["physical_pass"]
            done.add(row["clip"])
            print(f"{len(done)}/{len(records)}; physical_pass={passes}; {row['clip']} {row['physical_pass']} ({row['reason']})",flush=True)


if __name__=="__main__":
    run()
