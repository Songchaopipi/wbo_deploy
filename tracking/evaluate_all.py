"""Replay all verified library clips on isolated native loopback DDS domains."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parent
clips = yaml.safe_load((ROOT / "policy/motions/manifest.yaml").read_text())["clips"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if not 1 <= args.jobs <= 8:
        p.error("jobs must be between 1 and 8")
    out = ROOT / "logs" / ("all_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)

    domains = Queue()
    for number in range(args.jobs):
        domains.put(100 + number)

    def replay(clip):
        name = clip["name"]
        domain = domains.get()
        try:
            cmd = [sys.executable, str(ROOT / "launch.py"), "sim", "--clip", name,
                   "--headless", "--domain", str(domain)]
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            (out / f"{name}.log").write_text(result.stdout + result.stderr)
            print(f"{name}: {result.returncode}", flush=True)
            return {"clip": name, "exit_code": result.returncode}
        finally:
            domains.put(domain)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(replay, clips))
    (out / "summary.json").write_text(json.dumps(records, indent=2))
    print(out)
    return 0 if all(row["exit_code"] == 0 for row in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
