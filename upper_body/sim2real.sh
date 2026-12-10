#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <G1-network-interface> [--family F0|F1|F2|F3] [--sample 0..3]" >&2
  exit 2
fi
iface="$1"
shift
exec "${PYTHON:-python3}" g1_upper_runner.py --bundle "$PWD/policy" --real-robot --domain 0 --iface "$iface" "$@"
