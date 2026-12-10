#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# < 1 || $# > 2 )) || [[ $# == 2 && "$2" != --read-only ]]; then
  echo "Usage: $0 <G1-network-interface> [--read-only]" >&2
  exit 2
fi
PYTHON=${PYTHON:-python3}
policy=${WALK_POLICY:-model_15999}
case "$policy" in
  model_15999|model_12499) ;;
  *) echo "Unknown WALK_POLICY: $policy" >&2; exit 2;;
esac
exec "$PYTHON" g1_walking_runner.py --real-robot --domain 0 --iface "$1" --bundle "$PWD/policies/$policy" "${@:2}"
