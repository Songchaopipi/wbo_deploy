#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
policy=${WALK_POLICY:-model_15999}
case "$policy" in
  model_15999|model_12499) ;;
  *) echo "Unknown WALK_POLICY: $policy" >&2; exit 2;;
esac
exec "$PYTHON" sim_walking_test.py --bundle "$PWD/policies/$policy" "$@"
