#!/usr/bin/env bash
# Run only in an allocated four-GPU environment. The caller sets device visibility.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
stage=${1:?provide a stage}
shift
exec python3 "$root/benchmark/cb_admission/replay.py" --stage "$stage" \
    --model "${CB_MODEL:?}" --tokenizer "${CB_TOKENIZER:?}" \
    --requests "${CB_REQUESTS:?}" --results "${CB_RESULTS:?}" "$@"
