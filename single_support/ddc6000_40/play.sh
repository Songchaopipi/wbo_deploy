#!/usr/bin/env bash
# NWBO-DDC 6000 代 · 40 条单腿动作：同一编号先 sim2sim 再 sim2real。
#   bash single_support/ddc6000_40/play.sh                     # 列出编号
#   bash single_support/ddc6000_40/play.sh <编号>              # sim2sim（MuJoCo 窗口）
#   bash single_support/ddc6000_40/play.sh <编号> real [网卡]  # sim2real，网卡默认 enp7s0
#   bash single_support/ddc6000_40/play.sh <编号> preflight    # 离线检查，不连机器人
# 状态：40 条 sim2sim 已验，实机待测。
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname -- "$here")
bundle="$root/policies/ddc6000_diverse40"
mapfile -t clips < "$here/playlist40.txt"
if (($# == 0)); then printf '%s\n' "${clips[@]}" | nl -w2; exit 0; fi
[[ $1 =~ ^([1-9]|[1-3][0-9]|40)$ ]] || { echo "请输入 1–40" >&2; exit 2; }
clip=${clips[$1-1]}
actual=$(sha256sum "$bundle/params/policy.onnx" | awk '{print $1}')
printf '[DDC 6000] %s/%s actor=%s\n' "$1" "$clip" "${actual:0:12}"
case "${2:-sim}" in
  sim)       exec bash "$root/sim2sim/run_ddc.sh" --policy-dir "$bundle" --clip "$clip" ;;
  real)      export DDC_PROFILE="$root/../native/config/ddc_wbo_recovery/controller_hoist.yaml"
             echo "实机：LT+↑ 吊架上到标称姿态 → 放脚落地 → LT+← Holosoma 零速站立 → RT+A 播放 DDC → 播完回 Holosoma；LT+B 被动阻尼"
             exec bash "$root/sim2real/run_ddc.sh" --policy-dir "$bundle" --clip "$clip" --real-robot --network "${3:-enp7s0}" ;;
  preflight) exec bash "$root/sim2real/run_ddc.sh" --policy-dir "$bundle" --clip "$clip" --preflight ;;
  *) echo "模式: sim | real [网卡] | preflight" >&2; exit 2 ;;
esac
