#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
for policy in model_15999 model_12499; do
  "$PYTHON" "policies/$policy/native.py" "policies/$policy" "logs/parity/$policy" --parity-only
  cat "logs/parity/$policy/parity.json"
done
