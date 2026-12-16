#!/bin/bash
set -euo pipefail
umask 022
here=$(cd "$(dirname "$0")" && pwd)
cd "${CB_ROOT:?}"
out=${CB_OUT:?}
mkdir "$out/run"
export CB_OUT="$out/run"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -a python "$tmp/"
export PYTHONPATH="$here:$tmp/python:$PWD/benchmark/cb_admission:${PYTHONPATH:-}"
python - "$tmp/python/sglang/srt/model_executor/model_runner.py" <<'PY'
import sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
marker = "    def forward(\n        self,\n        forward_batch: ForwardBatch,"
if text.count(marker) != 1:
    raise RuntimeError("ModelRunner.forward signature changed")
path.write_text(text.replace(marker, "    from cb_probe import measure as _measure\n\n    @_measure\n" + marker))
PY
nvidia-smi --query-gpu=index,uuid --format=csv,noheader >"$out/devices"
diff <(cut -d, -f1,2 devices) "$out/devices"
python "$here/calibrate.py"
python -u "$here/knee.py" >"$out/engine.log" 2>&1 || { tail -15 "$out/engine.log" | cut -c1-240; exit 1; }
grep -E '^CYCLE|^EFFORT' "$out/engine.log"
python "$here/knee_report.py" "$CB_OUT"
