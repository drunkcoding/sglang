#!/usr/bin/env bash
# Four-GPU Qwen4 attention-DP x expert-parallel replay. Run in an
# instrumented checkout (see replay.py). Each cell owns all four GPUs.
set -euo pipefail
: "${MODEL:?}" "${TOKENIZER:?}" "${REQUESTS:?}" "${OUT:?}"
mode=${1:-window}
case "$mode" in
  window) flags=(--real-request-indices 0 1 2 3 --max-new-tokens 16 --repeat-new-tokens 64 64 64) ;;
  natural) flags=(--real-request-indices 1290 --natural-completion) ;;
  *) echo "Usage: $0 [window|natural]" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
export KV_PROBE_BATCH_FOUR=1
rc=0
for ep in 2 4; do
  for dp in 2 4 1; do
    name="${mode}-dp${dp}-ep${ep}"
    path="$OUT/$name"
    if [[ -e "$path" || -e "$path.log" || -e "$path.rc" ]]; then
      echo "Existing result: $path" >&2
      exit 2
    fi
    echo "BEGIN $name"
    status=0
    timeout -k 10s 250s python -u "$(dirname "$0")/replay.py" \
      --model qwen --model-dir "$MODEL" --tokenizer-dir "$TOKENIZER" \
      --request-file "$REQUESTS" --probe-dir "$path" --world-size 4 \
      --attn-dp-size "$dp" --ep-size "$ep" --paired --performance-only \
      "${flags[@]}" >"$path.log" 2>&1 || status=$?
    echo "$status" >"$path.rc"
    grep -E '^KV_(REAL|ROUND|NATURAL|PAIR decode)|^_LatencyRegression|^(RuntimeError|AssertionError|ValueError|TypeError):' "$path.log" | tail -18 | cut -c1-180 || true
    echo "END $name $status"
    if [[ $status != 0 ]]; then rc=1; fi
  done
done
exit "$rc"
