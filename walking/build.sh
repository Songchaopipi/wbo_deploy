#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
"$PYTHON" -m compileall -q g1_common.py g1_walking_runner.py sim_g1_mujoco.py sim_walking_test.py policies
"$PYTHON" -c 'import numpy, mujoco, onnxruntime, unitree_sdk2py; print("Runtime dependencies OK", mujoco.__version__, onnxruntime.__version__)'
