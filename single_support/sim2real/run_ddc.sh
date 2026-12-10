#!/usr/bin/env bash
# Native DDC sim2real: Bash selects one verified reference, then execs the
# wbc-g1-deploy C++ FSM. Python is intentionally absent from the runtime.
set -euo pipefail

DDC_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$DDC_ROOT/sim2real/wired_network.sh"
DEPLOY_ROOT="$(cd -- "$DDC_ROOT/../native" && pwd)"
DEFAULT_BUNDLE="$DDC_ROOT/policies/swinglinks3_24000_all1800_selected10"
CONTROLLER="$DEPLOY_ROOT/build/wbc_g1_ctrl"
PROFILE="${DDC_PROFILE:-$DEPLOY_ROOT/config/ddc_wbo_recovery/controller.yaml}"

POLICY_DIR="$DEFAULT_BUNDLE"
CLIP=""
NETWORK="enp7s0"
REAL_ROBOT=false
PREFLIGHT=false
DRY_RUN=false
JOYSTICK_DEBUG=false

usage() {
  cat <<'EOF'
DDC + Holosoma native C++ sim2real (no Python runtime)

Usage:
  bash sim2real/run_ddc.sh [options]

Offline C++ validation is the default. No DDS channel is initialized unless
--real-robot is explicitly supplied.

Options:
  --policy-dir DIR   Exported DDC bundle (default: selected 24k top10)
  --clip NAME        Clip from DIR/motions/manifest.yaml; default is first clip
  --network NIC      Wired Unitree DDS interface (local PC default: enp7s0;
                     onboard computer normally uses eth0)
  --real-robot       Allow motor commands (the default 24k bundle needs no lifecycle report)
  --joystick-debug   Print received buttons and blocked state transitions
  --preflight        Offline validation only (the default; accepted explicitly)
  --dry-run          Print the native C++ command without initializing DDS
  -h, --help         Show this help

Controls on hardware:
  LT + Up              enter active Holosoma zero-speed standing
  RT + A               fresh press after stable standing and operator confirmation
                       enters DDC and auto-plays one selected clip
  Reference completion automatically returns to Holosoma zero-speed standing
  RT + Left            request guarded return from DDC to standing
  LT + B               latched passive damping
EOF
}

while (($#)); do
  case "$1" in
    --policy-dir) POLICY_DIR="${2:?--policy-dir requires a directory}"; shift 2 ;;
    --clip) CLIP="${2:?--clip requires a clip name}"; shift 2 ;;
    --network) NETWORK="${2:?--network requires an interface}"; shift 2 ;;
    --real-robot) REAL_ROBOT=true; shift ;;
    --joystick-debug) JOYSTICK_DEBUG=true; shift ;;
    --preflight) PREFLIGHT=true; shift ;;
    --dry-run) DRY_RUN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

$PREFLIGHT && REAL_ROBOT=false

# Never silently fall back to an older checkpoint. Historical bundles remain
# available only when a caller explicitly provides --policy-dir.
POLICY_DIR="$(realpath -e "$POLICY_DIR")"
if [[ "$POLICY_DIR" == "$DEFAULT_BUNDLE" ]]; then
  CONTROLLER="$DEPLOY_ROOT/build/ddc_g1_ctrl"
  PROFILE="$DDC_ROOT/controller_24000.yaml"
fi
for required in bundle_manifest.json params/policy.onnx motions/manifest.yaml motions/motion_manifest.json; do
  [[ -f "$POLICY_DIR/$required" ]] || {
    printf 'Missing verified DDC bundle file: %s\n' "$POLICY_DIR/$required" >&2
    exit 1
  }
done
[[ -x "$CONTROLLER" ]] || {
  printf 'Missing C++ controller; run the package build script in g1_deployment\n' >&2
  exit 1
}

if [[ -z "$CLIP" ]]; then
  CLIP="$(awk '/^[[:space:]]*-[[:space:]]+name:/ {sub(/^[[:space:]]*-[[:space:]]+name:[[:space:]]*/, ""); print; exit}' \
    "$POLICY_DIR/motions/manifest.yaml")"
fi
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

if $REAL_ROBOT; then
  # The author released the 24k Top10 and the 6000-generation 40-clip bundles for
  # hardware without the ten-clip lifecycle report; other bundles still need it.
  if [[ "$POLICY_DIR" != "$DEFAULT_BUNDLE" && "$POLICY_DIR" != "$(realpath -e "$DDC_ROOT/policies/ddc6000_diverse40")" ]]; then
    python3 "$DDC_ROOT/sim2real/ddc_validation.py" --bundle "$POLICY_DIR" --controller "$CONTROLLER"
  fi
  ddc_validate_wired_interface "$NETWORK" /sys/class/net
fi

STAMP="$(date +%Y%m%d_%H%M%S_%N)"
RUN_ROOT="${DDC_REAL_RUN_ROOT:-$DDC_ROOT/logs/ddc_cpp_real}"
RUN_DIR="$RUN_ROOT/${STAMP}_${CLIP}"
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

# Rewrite only the DDC root/NominalReady/Tracking paths. HolosomaLoco keeps
# its own ONNX bundle and therefore cannot be accidentally replaced by DDC.
awk -v policy="$POLICY_DIR" -v motions="$MOTION_DIR" '
  /^  [A-Za-z_][A-Za-z0-9_]*:$/ {
    section=$0; sub(/^  /, "", section); sub(/:$/, "", section)
  }
  {
    if ($0 ~ /^policy_dir:/ ||
        ((section == "FixStand" || section == "Wbc_Tracking") &&
         $0 ~ /^    policy_dir:/)) sub(/policy_dir:.*/, "policy_dir: " policy)
    if ($0 ~ /^clips_dir:/ ||
        ((section == "FixStand" || section == "Wbc_Tracking") &&
         $0 ~ /^    clips_dir:/)) sub(/clips_dir:.*/, "clips_dir: " motions)
    print
  }
' "$PROFILE" >"$RUN_DIR/controller.yaml"

case "$(uname -m)" in
  aarch64|arm64) RUNTIME="onnxruntime-linux-aarch64-1.22.0" ;;
  x86_64|amd64) RUNTIME="onnxruntime-linux-x64-1.22.0" ;;
  *) printf 'Unsupported deployment architecture: %s\n' "$(uname -m)" >&2; exit 1 ;;
esac
FILTERED_LD="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | awk '!/\/opt\/ros\// && NF' | paste -sd: -)"
export LD_LIBRARY_PATH="${UNITREE_SDK_PREFIX:-$DEPLOY_ROOT/sdk-local}/lib:$DEPLOY_ROOT/thirdparty/$RUNTIME/lib:/opt/unitree_robotics/lib${FILTERED_LD:+:$FILTERED_LD}"

CONTROLLER_CMD=("$CONTROLLER" --config "$RUN_DIR/controller.yaml" --real-robot --network "$NETWORK" --log)
$JOYSTICK_DEBUG && CONTROLLER_CMD+=(--joystick-debug)
PREFLIGHT_CMD=("${CONTROLLER_CMD[@]}" --preflight)

print_command() { printf '%q ' "$@"; printf '\n'; }
if $DRY_RUN; then
  printf '[DDC selected clip] %s\n' "$POLICY_DIR/motions/$CLIP_FILE"
  printf '[DDC C++ preflight] '; print_command "${PREFLIGHT_CMD[@]}"
  if $REAL_ROBOT; then
    printf '[DDC C++ hardware] '; print_command "${CONTROLLER_CMD[@]}"
  fi
  printf '[DDC generated config] %s\n' "$RUN_DIR/controller.yaml"
  exit 0
fi

printf '[DDC] native C++ offline preflight: DDC -> Holosoma, clip=%s\n' "$CLIP"
(cd "$DEPLOY_ROOT" && "${PREFLIGHT_CMD[@]}") | tee "$RUN_DIR/preflight.log"
if ! $REAL_ROBOT; then
  printf '[DDC] offline C++ preflight passed; DDS was not initialized. Log: %s\n' "$RUN_DIR/preflight.log"
  exit 0
fi

cat <<'EOF'
[DDC] REAL ROBOT C++ FSM OVER WIRED ETHERNET
  LT+Up: Holosoma zero-speed standing (walking disabled)
  Wait until standing is settled; verify physical support with the operator.
  Release buttons, then RT+A: guarded DDC entry and auto-play
  Reference completion: automatic return to Holosoma zero-speed standing
  RT+Left: guarded manual return from DDC to standing
  LT+B: latched passive damping
EOF
export WBC_DDC_CONTROLLER_CSV="$RUN_DIR/controller.csv"
cd "$DEPLOY_ROOT"
exec "${CONTROLLER_CMD[@]}"
