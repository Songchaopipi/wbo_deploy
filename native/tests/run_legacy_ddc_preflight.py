"""Preserve the lifecycle-v1 rejection using a compact retained-actor fixture."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--mode", choices=["sim", "real"], required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ddc_legacy_preflight_") as temporary:
        root = Path(temporary)
        shutil.copytree(args.baseline / "params", root / "params")
        config_path = root / "params/config.json"
        config = json.loads(config_path.read_text())
        config["terminal_recovery"]["lifecycle_version"] = 1
        config_path.write_text(json.dumps(config))
        manifest = json.loads((args.baseline / "bundle_manifest.json").read_text())
        manifest["files"]["params/config.json"] = {
            "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "size": config_path.stat().st_size,
        }
        (root / "bundle_manifest.json").write_text(json.dumps(manifest))
        command = [str(args.binary), "--preflight", "--config", str(args.controller),
                   "--policy-dir", str(root)]
        command += (["--sim-reference-start", "--network", "lo"] if args.mode == "sim"
                    else ["--real-robot"])
        result = subprocess.run(command, text=True, capture_output=True, timeout=30)
        output = result.stdout + result.stderr
        if result.returncode == 0 or "lifecycle version 2" not in output:
            raise RuntimeError(f"Expected lifecycle-v1 rejection, rc={result.returncode}:\n{output}")
        print(f"Legacy DDC {args.mode} offline preflight correctly rejected lifecycle version 1")


if __name__ == "__main__":
    main()
