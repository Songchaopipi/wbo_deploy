#!/usr/bin/env bash
# Native DDC sim2sim: C++ MuJoCo plant + C++ wbc_g1_ctrl over loopback DDS.
# Python is intentionally not part of the runtime path. The .pt -> ONNX/NPZ
# conversion is an offline export step performed before this launcher is used.
set -euo pipefail

DDC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEPLOY_ROOT="$(cd -- "$DDC_ROOT/../native" && pwd)"
DEFAULT_BUNDLE="$DDC_ROOT/policies/swinglinks3_24000_all1800_selected10"
CONTROLLER="$DEPLOY_ROOT/build/wbc_g1_ctrl"
PLANT="$DEPLOY_ROOT/build-plant/unitree_mujoco_wbc"
PROFILE="${DDC_PROFILE:-$DEPLOY_ROOT/config/ddc_wbo_recovery/controller.yaml}"

POLICY_DIR="$DEFAULT_BUNDLE"
CLIP=""
HEADLESS=false
PREFLIGHT=false
DRY_RUN=false
DURATION=0
DOMAIN_ID=$(( $$ % 180 + 1 ))

usage() {
  cat <<'EOF'
DDC C++ sim2sim (no Python runtime)

Usage:
  bash sim2sim/run_ddc.sh [options]

Options:
  --policy-dir DIR   Exported DDC ONNX bundle (default: selected 24k top10)
  --clip NAME        Clip name from DIR/motions/manifest.yaml; default is first clip
  --headless         Run the native MuJoCo C++ plant without a window
  --duration SEC     Stop after SEC wall-clock seconds; 0 runs until Ctrl-C
  --domain-id N      Isolated loopback DDS domain, 1..200 (default: per-launch)
  --preflight        Run only the C++ offline bundle/observation/inference checks
  --dry-run          Print the two native C++ commands without starting DDS
  -h, --help         Show this help
EOF
}

while (($#)); do
  case "$1" in
    --policy-dir) POLICY_DIR="${2:?--policy-dir requires a directory}"; shift 2 ;;
    --clip) CLIP="${2:?--clip requires a clip name}"; shift 2 ;;
    --headless) HEADLESS=true; shift ;;
    --duration) DURATION="${2:?--duration requires seconds}"; shift 2 ;;
    --domain-id) DOMAIN_ID="${2:?--domain-id requires an integer}"; shift 2 ;;
    --preflight) PREFLIGHT=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$DOMAIN_ID" =~ ^[0-9]+$ ]] && ((DOMAIN_ID >= 1 && DOMAIN_ID <= 200)) || {
  printf 'Simulation --domain-id must be an integer in 1..200\n' >&2
  exit 2
}

POLICY_DIR="$(realpath -e "$POLICY_DIR")"
if [[ "$POLICY_DIR" == "$DEFAULT_BUNDLE" ]]; then
  CONTROLLER="$DEPLOY_ROOT/build/ddc_g1_ctrl"
  PROFILE="$DDC_ROOT/controller_24000.yaml"
fi
[[ -f "$POLICY_DIR/bundle_manifest.json" ]] || {
  printf 'Missing DDC bundle manifest: %s\n' "$POLICY_DIR/bundle_manifest.json" >&2
  exit 1
}
[[ -f "$POLICY_DIR/params/policy.onnx" ]] || {
  printf 'Missing exported DDC policy: %s\n' "$POLICY_DIR/params/policy.onnx" >&2
  exit 1
}
[[ -f "$POLICY_DIR/motions/manifest.yaml" ]] || {
  printf 'Missing DDC motion manifest: %s\n' "$POLICY_DIR/motions/manifest.yaml" >&2
  exit 1
}

if [[ -z "$CLIP" ]]; then
  CLIP="$(awk '/^[[:space:]]*-[[:space:]]+name:/ {sub(/^[[:space:]]*-[[:space:]]+name:[[:space:]]*/, ""); print; exit}' \
    "$POLICY_DIR/motions/manifest.yaml")"
fi
[[ -n "$CLIP" ]] || { printf 'No clip found in bundle manifest\n' >&2; exit 1; }
[[ "$CLIP" =~ ^[A-Za-z0-9_.-]+$ ]] || {
  printf 'Unsafe or invalid clip name: %s\n' "$CLIP" >&2
  exit 1
}

CLIP_FILE="$(awk -v wanted="$CLIP" '
  /^[[:space:]]*-[[:space:]]+name:/ {
    name=$0; sub(/^[[:space:]]*-[[:space:]]+name:[[:space:]]*/, "", name); selected=(name==wanted); next
  }
  selected && /^[[:space:]]*file:/ {
    file=$0; sub(/^[[:space:]]*file:[[:space:]]*/, "", file); print file; exit
  }
' "$POLICY_DIR/motions/manifest.yaml")"
[[ -n "$CLIP_FILE" && "$CLIP_FILE" == "$(basename -- "$CLIP_FILE")" \
   && "$CLIP_FILE" =~ ^[A-Za-z0-9_.-]+$ && -f "$POLICY_DIR/motions/$CLIP_FILE" ]] || {
  printf 'Clip is not in the exported bundle: %s\n' "$CLIP" >&2
  exit 1
}

case "$DURATION" in
  ''|*[!0-9.]*) printf 'Invalid --duration: %s\n' "$DURATION" >&2; exit 2 ;;
esac
awk -v value="$DURATION" 'BEGIN {exit !(value >= 0)}' || {
  printf 'Invalid --duration: %s\n' "$DURATION" >&2
  exit 2
}

# Keep the exact measured plant scene for each selected reference.
SCENE="$POLICY_DIR/robot/scene.xml"
if [[ -f "$POLICY_DIR/motions/scenes.tsv" ]]; then
  if ! IFS=$'\t' read -r scene_rel scene_sha < <(
      awk -F '\t' -v clip="$CLIP" 'NR>1 && $1==clip {print $2 "\t" $3; exit}' "$POLICY_DIR/motions/scenes.tsv"); then
    printf 'Missing measured plant scene for %s\n' "$CLIP" >&2
    exit 1
  fi
  [[ "$scene_rel" =~ ^robot/scene_[0-9a-f]{12}\.xml$ && "$scene_sha" =~ ^[0-9a-f]{64}$ &&
     -f "$POLICY_DIR/$scene_rel" && ! -L "$POLICY_DIR/$scene_rel" ]] || {
    printf 'Invalid measured plant scene path for %s\n' "$CLIP" >&2
    exit 1
  }
  SCENE="$POLICY_DIR/$scene_rel"
  [[ "$(sha256sum "$SCENE" | awk '{print $1}')" == "$scene_sha" ]] || {
    printf 'Measured plant scene hash changed for %s\n' "$CLIP" >&2
    exit 1
  }
fi

STAMP="$(date +%Y%m%d_%H%M%S_%N)"
RUN_DIR="$DDC_ROOT/logs/ddc_cpp_sim2sim/${STAMP}_${CLIP}"
MOTION_DIR="$RUN_DIR/motions"
mkdir -p "$MOTION_DIR"
cp --reflink=auto "$POLICY_DIR/motions/$CLIP_FILE" "$MOTION_DIR/$CLIP_FILE"
cat >"$MOTION_DIR/manifest.yaml" <<EOF
clips:
- name: $CLIP
  file: $CLIP_FILE
default: $CLIP
EOF

CLIP_SHA="$(sha256sum "$MOTION_DIR/$CLIP_FILE" | awk '{print $1}')"
PLAYLIST_SHA="$(sha256sum "$MOTION_DIR/manifest.yaml" | awk '{print $1}')"
CLIP_SIZE="$(stat -c %s "$MOTION_DIR/$CLIP_FILE")"
PLAYLIST_SIZE="$(stat -c %s "$MOTION_DIR/manifest.yaml")"
cat >"$MOTION_DIR/motion_manifest.json" <<EOF
{
  "schema_version": "wbc_motion_library_v1",
  "files": {
    "manifest.yaml": {"sha256": "$PLAYLIST_SHA", "size": $PLAYLIST_SIZE},
    "$CLIP_FILE": {"sha256": "$CLIP_SHA", "size": $CLIP_SIZE}
  }
}
EOF

# Bind only DDC NominalReady/Tracking to the selected DDC bundle.  The native
# terminal standing actor has its own policy_dir and must never be rewritten to
# the DDC directory (the two ONNX files have different contracts).
awk -v policy="$POLICY_DIR" -v motions="$MOTION_DIR" '
  /^  [A-Za-z_][A-Za-z0-9_]*:$/ {
    section=$0
    sub(/^  /, "", section)
    sub(/:$/, "", section)
  }
  {
    if ($0 ~ /^policy_dir:/ ||
        ((section == "FixStand" || section == "Wbc_Tracking") &&
         $0 ~ /^    policy_dir:/)) {
      sub(/policy_dir:.*/, "policy_dir: " policy)
    }
    if ($0 ~ /^clips_dir:/ ||
        ((section == "FixStand" || section == "Wbc_Tracking") &&
         $0 ~ /^    clips_dir:/)) {
      sub(/clips_dir:.*/, "clips_dir: " motions)
    }
    if ($0 ~ /^[[:space:]]*require_held_deadman:/)
      sub(/require_held_deadman:.*/, "require_held_deadman: false")
    if (section == "Wbc_Tracking" && $0 ~ /^    deadman:/)
      sub(/deadman:.*/, "deadman: \"\"")
    print
  }
' "$PROFILE" >"$RUN_DIR/controller.yaml"

HEADLESS_VALUE=false
$HEADLESS && HEADLESS_VALUE=true
PLANT_CMD=("$PLANT" --robot g1 --scene "$SCENE" --network lo --domain_id "$DOMAIN_ID"
  --headless "$HEADLESS_VALUE" --start_paused 1 --auto_start_delay_s 0
  --camera_track_body pelvis --camera_azimuth 180 --camera_elevation -10 --camera_distance 3)
CONTROLLER_CMD=("$CONTROLLER" --config "$RUN_DIR/controller.yaml" --network lo
  --domain-id "$DOMAIN_ID"
  --policy-dir "$POLICY_DIR" --clips-dir "$MOTION_DIR" --sim-reference-start --log)
PREFLIGHT_CMD=("${CONTROLLER_CMD[@]}" --preflight)

print_command() { printf '%q ' "$@"; printf '\n'; }

if $DRY_RUN; then
  printf '[DDC native plant] '; print_command "${PLANT_CMD[@]}"
  printf '[DDC C++ controller] '; print_command "${CONTROLLER_CMD[@]}"
  printf '[DDC selected clip] %s\n' "$POLICY_DIR/motions/$CLIP_FILE"
  exit 0
fi

[[ -x "$CONTROLLER" ]] || {
  printf 'Missing C++ controller; run the package build script in g1_deployment\n' >&2
  exit 1
}
if ! $PREFLIGHT; then
  [[ -x "$PLANT" ]] || {
    printf 'Missing native C++ MuJoCo plant; run the package build script in g1_deployment\n' >&2
    exit 1
  }
  if ! $HEADLESS && [[ -z "${DISPLAY:-}" ]]; then
    printf 'DISPLAY is unset; add --headless or run from a desktop session\n' >&2
    exit 1
  fi
fi

case "$(uname -m)" in
  x86_64|amd64) RUNTIME="onnxruntime-linux-x64-1.22.0" ;;
  aarch64|arm64) RUNTIME="onnxruntime-linux-aarch64-1.22.0" ;;
  *) printf 'Unsupported deployment architecture: %s\n' "$(uname -m)" >&2; exit 1 ;;
esac
RUNTIME_LIB="$DEPLOY_ROOT/thirdparty/$RUNTIME/lib"
FILTERED_LD="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | awk '!/\/opt\/ros\// && NF' | paste -sd: -)"
export LD_LIBRARY_PATH="${UNITREE_SDK_PREFIX:-$DEPLOY_ROOT/sdk-local}/lib:$DEPLOY_ROOT/sim2sim/plant/mujoco/lib:$RUNTIME_LIB:/opt/unitree_robotics/lib${FILTERED_LD:+:$FILTERED_LD}"
unset MUJOCO_GL PYOPENGL_PLATFORM

printf '[DDC] C++ preflight: iteration/bundle/obs123/goal363/action29\n'
(cd "$DEPLOY_ROOT" && "${PREFLIGHT_CMD[@]}") | tee "$RUN_DIR/preflight.log"
if $PREFLIGHT; then
  printf '[DDC] C++ preflight passed. Log: %s\n' "$RUN_DIR/preflight.log"
  exit 0
fi

PLANT_PID=''
CONTROLLER_PID=''
stop_native() {
  trap - INT TERM EXIT
  [[ -z "$CONTROLLER_PID" ]] || kill -TERM "$CONTROLLER_PID" 2>/dev/null || true
  [[ -z "$PLANT_PID" ]] || kill -TERM "$PLANT_PID" 2>/dev/null || true
  [[ -z "$CONTROLLER_PID" ]] || wait "$CONTROLLER_PID" 2>/dev/null || true
  [[ -z "$PLANT_PID" ]] || wait "$PLANT_PID" 2>/dev/null || true
}
trap stop_native INT TERM EXIT

printf '[DDC] starting native MuJoCo C++ plant; log: %s\n' "$RUN_DIR/plant.log"
(cd "$DEPLOY_ROOT" && export WBC_DDC_PLANT_CSV="$RUN_DIR/plant.csv" \
  && exec "${PLANT_CMD[@]}") >"$RUN_DIR/plant.log" 2>&1 &
PLANT_PID=$!
sleep 0.5
kill -0 "$PLANT_PID" 2>/dev/null || {
  cat "$RUN_DIR/plant.log" >&2
  printf 'Native MuJoCo plant exited during startup\n' >&2
  exit 1
}

printf '[DDC] starting %s C++ FSM; log: %s\n' "${CONTROLLER##*/}" "$RUN_DIR/controller.log"
(cd "$DEPLOY_ROOT" && export WBC_DDC_CONTROLLER_CSV="$RUN_DIR/controller.csv" \
  && exec "${CONTROLLER_CMD[@]}") >"$RUN_DIR/controller.log" 2>&1 &
CONTROLLER_PID=$!

START_NS="$(date +%s%N)"
while kill -0 "$PLANT_PID" 2>/dev/null && kill -0 "$CONTROLLER_PID" 2>/dev/null; do
  if awk -v limit="$DURATION" 'BEGIN {exit !(limit > 0)}'; then
    NOW_NS="$(date +%s%N)"
    if awk -v start="$START_NS" -v now="$NOW_NS" -v limit="$DURATION" \
      'BEGIN {exit !((now-start)/1000000000 >= limit)}'; then
      printf '[DDC] requested duration reached: %ss\n' "$DURATION"
      break
    fi
  fi
  sleep 0.1
done

PLANT_STATUS=0
CONTROLLER_STATUS=0
kill -0 "$PLANT_PID" 2>/dev/null || wait "$PLANT_PID" || PLANT_STATUS=$?
kill -0 "$CONTROLLER_PID" 2>/dev/null || wait "$CONTROLLER_PID" || CONTROLLER_STATUS=$?
# Exclude the deliberate SIGTERM -> damping shutdown tail from the task
# completion measurement. Keep the raw CSV unchanged for inspection.
MEASUREMENT_CONTROLLER_ROWS=0
MEASUREMENT_PLANT_ROWS=0
[[ ! -f "$RUN_DIR/controller.csv" ]] || MEASUREMENT_CONTROLLER_ROWS="$(wc -l <"$RUN_DIR/controller.csv")"
[[ ! -f "$RUN_DIR/plant.csv" ]] || MEASUREMENT_PLANT_ROWS="$(wc -l <"$RUN_DIR/plant.csv")"
printf 'controller_rows\t%s\nplant_rows\t%s\n' \
  "$MEASUREMENT_CONTROLLER_ROWS" "$MEASUREMENT_PLANT_ROWS" >"$RUN_DIR/measurement_cutoff.tsv"
stop_native

if grep 'Safety stop:' "$RUN_DIR/controller.log" | grep -v 'Process shutdown requested' >"$RUN_DIR/faults.log"; then
  cat "$RUN_DIR/faults.log" >&2
  printf 'DDC C++ controller triggered a deployment safety stop\n' >&2
  exit 1
fi
if ((PLANT_STATUS != 0 || CONTROLLER_STATUS != 0)); then
  printf 'Native process exited unexpectedly: plant=%d controller=%d; logs: %s\n' \
    "$PLANT_STATUS" "$CONTROLLER_STATUS" "$RUN_DIR" >&2
  exit 1
fi

[[ -s "$RUN_DIR/controller.csv" && -s "$RUN_DIR/plant.csv" ]] || {
  printf 'Native C++ runtime did not produce lifecycle telemetry: %s\n' "$RUN_DIR" >&2
  exit 1
}
read -r TRACKING_ROWS STAND_ROWS LAST_MODE < <(awk -F, -v limit="$MEASUREMENT_CONTROLLER_ROWS" '
  NR>limit { exit }
  NR==1 { for(i=1;i<=NF;++i) if($i=="mode") mode=i; next }
  { if($mode=="tracking") ++tracking; if($mode=="nominal_stand") ++stand; last=$mode }
  END { print tracking+0, stand+0, last }
' "$RUN_DIR/controller.csv")
if ((TRACKING_ROWS == 0)); then
  printf 'Native lifecycle never entered C++ tracking; logs: %s\n' "$RUN_DIR" >&2
  exit 1
fi
if grep -q 'Clip completed:' "$RUN_DIR/controller.log" && \
   { ((STAND_ROWS == 0)) || [[ "$LAST_MODE" != nominal_stand ]]; }; then
  printf 'DDC reference completed without C++ nominal standing handoff; logs: %s\n' "$RUN_DIR" >&2
  exit 1
fi

PLANT_SUMMARY=''
if ! PLANT_SUMMARY="$(awk -F, -v limit="$MEASUREMENT_PLANT_ROWS" '
  function abs(x){return x<0?-x:x}
  NR>limit { exit }
  NR==1 {
    for(i=1;i<=NF;++i) col[$i]=i
    next
  }
  {
    z=$(col["body_z_m"]); roll=$(col["roll_rad"]); pitch=$(col["pitch_rad"])
    forbidden=$(col["forbidden_floor_count"]); arm=$(col["arm_torso_count"])
    lf=$(col["left_ground_force_n"]); rf=$(col["right_ground_force_n"])
    if(rows==0 || z<min_z) min_z=z
    if(forbidden>max_forbidden) max_forbidden=forbidden
    if(arm>max_arm) max_arm=arm
    final_z=z; final_roll=roll; final_pitch=pitch; final_lf=lf; final_rf=rf; ++rows
  }
  END {
    printf "rows=%d min_z=%.3f final_z=%.3f final_tilt=(%.3f,%.3f) final_forces=(%.1f,%.1f) forbidden=%d arm_torso=%d", rows,min_z,final_z,final_roll,final_pitch,final_lf,final_rf,max_forbidden,max_arm
    if(rows==0 || min_z<.35 || max_forbidden>0) exit 2
    if(complete && (final_z<.5 || abs(final_roll)>.5 || abs(final_pitch)>.5 || final_lf<10 || final_rf<10)) exit 3
  }
' complete="$(grep -q 'Clip completed:' "$RUN_DIR/controller.log" && printf 1 || printf 0)" "$RUN_DIR/plant.csv")"; then
  printf 'Native plant telemetry failed physical checks: %s; logs: %s\n' "$PLANT_SUMMARY" "$RUN_DIR" >&2
  exit 1
fi
printf '[DDC] Native telemetry validation passed: tracking_rows=%d nominal_stand_rows=%d; %s\n' \
  "$TRACKING_ROWS" "$STAND_ROWS" "$PLANT_SUMMARY"
printf '[DDC] native C++ sim2sim stopped cleanly. Logs: %s\n' "$RUN_DIR"
