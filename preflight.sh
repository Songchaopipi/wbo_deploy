#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="${PYTHON:-python3}"
ctest --test-dir native/build --output-on-failure \
  -R '^(deploy_safety_test|nominal_stand_handoff_test|simulation_start_sequence_test|lowstate_integrity_test|holosoma_policy_test)$'
bash walking/preflight.sh
"$py" upper_body/policy/native.py upper_body/policy upper_body/parity_check --parity-only
"$py" tracking/launch.py qualify
"$py" tracking/launch.py preflight
bash single_support/sim2real/run_ddc.sh --preflight
