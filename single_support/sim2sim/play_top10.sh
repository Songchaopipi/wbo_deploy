#!/usr/bin/env bash
# Latest 24k actor; 10 full-library screened formal-action candidates.
# Simulation only. Existing hardware safety/terminal checks are unchanged.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
table=latest24000_top10.tsv
if (($#==0)) || [[ "$1" == --list ]]; then
    cat "$table"
    exit 0
fi
sel="$1"; shift
entry=$(awk -F '\t' -v sel="$sel" 'NR>1 && ($1==sel || $2==sel) {print $2 "\t" $3; exit}' "$table")
if [[ -z "$entry" ]]; then echo "Unknown selection; use --list" >&2; exit 1; fi
IFS=$'\t' read -r clip bundle <<<"$entry"
exec bash sim2sim/run_ddc.sh --policy-dir "policies/$bundle" --clip "$clip" "$@"
