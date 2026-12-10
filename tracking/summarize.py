"""Summarize completed native loopback runs from a batch evaluation directory."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    args = p.parse_args()
    batch = args.batch.resolve()
    records = json.loads((batch / "summary.json").read_text())
    rows = []
    for trial in records:
        clip = trial["clip"]
        log = (batch / f"{clip}.log").read_text()
        run = Path(log.rsplit("; logs: ", 1)[1].splitlines()[0])
        # Paths printed at execution may be from the original package location.
        run = ROOT / "logs" / run.parent.name / run.name
        status = json.loads((run / "measurement_end.json").read_text())
        with (run / "plant.csv").open() as f:
            data = list(csv.DictReader(f))
        def values(key):
            return [float(row[key]) for row in data]
        faults = status["faults"]
        if len(data):
            z = values("body_z_m")
            tilt = max(max(abs(v) for v in values("roll_rad")),
                       max(abs(v) for v in values("pitch_rad")))
            row = dict(clip=clip, exit_code=trial["exit_code"], reason=status["stop_reason"],
                       duration_s=values("sim_time_s")[-1], min_pelvis_height_m=min(z),
                       final_pelvis_height_m=z[-1], peak_abs_roll_or_pitch_deg=math.degrees(tilt),
                       max_forbidden_floor_contact_count=max(values("forbidden_floor_count")),
                       max_arm_torso_contact_count=max(values("arm_torso_count")))
        else:
            row = dict(clip=clip, exit_code=trial["exit_code"], reason=status["stop_reason"])
        row.update(faults=" | ".join(faults), logs=str(run.relative_to(ROOT)))
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (batch / "physical_summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Controller completions {sum(row['exit_code'] == 0 for row in rows)}/{len(rows)}")
    print(batch / "physical_summary.csv")


if __name__ == "__main__":
    main()
