#!/usr/bin/env bash
set -eu
dir=$(cd "$(dirname "$0")" && pwd)
clips=(
  big_light_two_hands_hold_long_R_001__A508
  idle_vigilance_loop_R_001__A503
  pass_beer_R_002__A533_M
  neutral_turning_around_R_003__A097
  Turn_Start_Walk_0315_001__A020
  turn_start_walk_0000_003__A022
  Turn_Start_Walk_0225_001__A019_M
  turn_start_walk_0000_003__A021
  dance_basic_turn_v2_270_R_003__A308
  dance_basic_turn_v1_270_R_002__A308
)
if [[ $# == 0 ]]; then
  printf '%s\n' "${clips[@]}" | cat -n
  exit
fi
[[ $1 =~ ^([1-9]|10)$ ]] || { echo '请选择 1–10' >&2; exit 2; }
clip=${clips[$1-1]}
shift
echo "$clip"
exec "$dir/../../.venv/bin/python" "$dir/run.py" "$@" --clip "$clip" --playlist "${clips[@]}"
