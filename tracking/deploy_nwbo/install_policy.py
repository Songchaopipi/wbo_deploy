"""Install a parity-checked tracker export into deploy_nwbo/policy.

Copies policy.onnx, config.json, export_report.json and the native replay fixture
from a build_tracking_cpp.py output, refuses any config change beyond the actor
hashes or a different WBO graph, then refreshes the bundle manifest. Run
`run.py qualify` afterwards to rebind it to the local controller binary.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import launch  # noqa: E402

POLICY = Path(__file__).resolve().parent / "policy"
SWAPPED = ("params/policy.onnx", "params/config.json", "params/export_report.json",
           "validation/native_replay.npz")


def main():
    global POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="build_tracking_cpp.py output directory")
    parser.add_argument("--bundle", type=Path, default=POLICY, help="target policy bundle directory")
    args = parser.parse_args()
    export = args.export.resolve(strict=True)
    POLICY = args.bundle.resolve(strict=True)
    new = json.loads((export / "params/config.json").read_text())
    old = json.loads((POLICY / "params/config.json").read_text())
    changed = {key for key in new.keys() | old.keys() if new.get(key) != old.get(key)}
    if not changed <= {"actor_checkpoint_sha256", "policy_sha256"}:
        raise SystemExit(f"Config changed beyond actor hashes: {sorted(changed)}")
    if launch.digest(export / "params/wbo_evaluation.onnx") != launch.digest(POLICY / "params/wbo_evaluation.onnx"):
        raise SystemExit("Frozen WBO graph differs")
    report = json.loads((export / "params/export_report.json").read_text())
    if not report.get("passed"):
        raise SystemExit("Export report did not pass")
    for rel in SWAPPED:
        shutil.copy2(export / rel, POLICY / rel)
    manifest = json.loads((POLICY / "bundle_manifest.json").read_text())
    manifest["files"] = {str(p.relative_to(POLICY)): {"sha256": launch.digest(p), "size": p.stat().st_size}
                         for p in sorted(POLICY.rglob("*")) if p.is_file() and p.name != "bundle_manifest.json"}
    (POLICY / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"policy_sha256": report["policy_sha256"],
                      "actor_sha256": report["actor_checkpoint_sha256"]}, indent=1))


if __name__ == "__main__":
    main()
