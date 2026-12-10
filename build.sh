#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"
jobs="${JOBS:-4}"
mode="${1:-all}"
case "$mode" in all|--real-only) ;; *) echo "Usage: bash build.sh [--real-only]" >&2; exit 2;; esac
sdk="${UNITREE_SDK_PREFIX:-/opt/unitree_robotics}"
if [[ ! -f "$sdk/lib/cmake/unitree_sdk2/unitree_sdk2Config.cmake" ]]; then
  sdk="$root/native/sdk-local"
  cmake -S native/thirdparty/unitree_sdk2 -B native/sdk-build \
    -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$sdk"
  cmake --install native/sdk-build
fi
export UNITREE_SDK_PREFIX="$sdk"
export LD_LIBRARY_PATH="$sdk/lib:${LD_LIBRARY_PATH:-}"
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$sdk" -Dunitree_sdk2_DIR="$sdk/lib/cmake/unitree_sdk2" -DBUILD_TESTING=ON
cmake --build native/build --parallel "$jobs" --target wbc_g1_ctrl ddc_g1_ctrl g1_motor_temperatures \
  supermimic_tracking_parity deploy_safety_test nominal_stand_handoff_test \
  simulation_start_sequence_test lowstate_integrity_test holosoma_policy_test
if [[ "$mode" == all ]]; then
  mujoco_root="${MUJOCO_SIMULATE_ROOT:-$root/native/sim2sim/plant}"
  if [[ "$(uname -m)" != x86_64 && -z "${MUJOCO_SIMULATE_ROOT:-}" ]]; then
    echo 'For ARM simulation, set MUJOCO_SIMULATE_ROOT to the matching MuJoCo 3.3.6 SDK layout. For onboard deployment run bash build.sh --real-only.' >&2
    exit 2
  fi
  cmake -S native/sim2sim/plant -B native/build-plant -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$sdk" -Dunitree_sdk2_DIR="$sdk/lib/cmake/unitree_sdk2" \
    -DMUJOCO_SIMULATE_ROOT="$mujoco_root"
  cmake --build native/build-plant --parallel "$jobs"
fi
bash walking/build.sh
"${PYTHON:-python3}" -m compileall -q upper_body
