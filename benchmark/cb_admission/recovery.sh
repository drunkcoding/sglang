#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=${CB_OUT:?}
export SGLANG_TEST_RETRACT_INTERVAL=32
failed=0
for stage in control forced horizon; do
  echo "BEGIN $stage"
  export SGLANG_TEST_RETRACT=0
  if [[ "$stage" == forced ]]; then export SGLANG_TEST_RETRACT=1; fi
  if python -u "$here/capacity.py" "$stage" --model "${CB_MODEL:?}" \
    --tokenizer "${CB_TOKENIZER:?}" --requests "${CB_REQUESTS:?}" --cap 8 \
    --reference "${CB_REFERENCE:?}" --results "$out" >"$out/$stage.log" 2>&1; then
    grep -E '^RECOVERY|^HORIZON' "$out/$stage.log"
  else
    tail -10 "$out/$stage.log" | cut -c1-220
    failed=1
  fi
done
exit "$failed"
