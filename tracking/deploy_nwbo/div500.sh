#!/usr/bin/env bash
# 500 条筛选轨迹：同一编号先 sim2sim 再 sim2real，两者用同一策略包、同一入场/交接配置。
#   bash tracking/deploy_nwbo/div500.sh <编号>                 # sim2sim（MuJoCo 窗口）
#   bash tracking/deploy_nwbo/div500.sh <编号> real <网卡>     # sim2real，例如 enp7s0
#   bash tracking/deploy_nwbo/div500.sh <编号> preflight       # 离线检查实机配置，不连机器人
# 编号与类别见 div500_list.txt。
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
export NWBO_TRACKING_BUNDLE="$dir/policy_v4full_div500"
py="$dir/../../.venv/bin/python"
[[ $# -ge 1 ]] || { cat "$dir/div500_list.txt"; exit 0; }
id=$(printf "%03d" "$((10#$1))")
clip=$(ls "$NWBO_TRACKING_BUNDLE/motions" | grep "^${id}_" | sed 's/\.npz$//' | head -1)
[[ -n "$clip" ]] || { echo "没有编号 $id" >&2; exit 2; }
echo "== $clip"
case "${2:-sim}" in
  sim)       exec "$py" "$dir/run.py" sim --gui --domain 156 --clip "$clip" ;;
  real)      [[ -n "${3:-}" ]] || { echo "real 需要网卡名，例如 enp7s0" >&2; exit 2; }
             exec "$py" "$dir/run.py" real --network "$3" --clip "$clip" ;;
  preflight) exec "$py" "$dir/run.py" preflight --clip "$clip" ;;
  *) echo "模式: sim | real <网卡> | preflight" >&2; exit 2 ;;
esac
