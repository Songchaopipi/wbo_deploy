#!/usr/bin/env bash
# Fixed 24k selection, offline by default.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
bundle=policies/swinglinks3_24000_all1800_selected10
table=latest24000_top10.tsv
if (($#==0)) || [[ "$1" == --list ]]; then
    cat "$table"
    exit 0
fi
sel="$1"; shift
entry=$(awk -F '\t' -v sel="$sel" 'NR>1 && ($1==sel || $2==sel) {print $2 "\t" $3; exit}' "$table")
if [[ -z "$entry" ]]; then echo "Unknown selection; use --list" >&2; exit 1; fi
IFS=$'\t' read -r clip listed <<<"$entry"
[[ "$bundle" == "policies/$listed" ]] || { echo "Unexpected policy selection" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
      --policy-dir|--clip) echo "This launcher pins the 24k policy and selected clip" >&2; exit 2 ;;
    esac
done
actual=$(sha256sum "$bundle/params/policy.onnx" | awk '{print $1}')
[[ "$actual" == d6a709e62b2d9b18a1834a0f4219ee631c3f30bdf3a100064085a9c367208795 ]] || {
    echo "Unexpected 24k actor ONNX hash" >&2; exit 1;
}
printf '[DDC 24k] index/clip=%s/%s actor=%s\n' "$sel" "$clip" "$actual"
exec bash sim2real/run_ddc.sh --policy-dir "$bundle" --clip "$clip" "$@"
