#!/usr/bin/env bash
# Measure one fixed request mix with enough queued work to fill the scheduler.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../../python${PYTHONPATH:+:$PYTHONPATH}"
out=${1:?new result directory required}
reference=${2:?path to the original det1.json required}
shift 2
mkdir "$out"
for stage in off1 off2 Bdet A1 B1 B2 A2; do
  echo "BEGIN $stage"
  python3 -u "$here/capacity.py" "$stage" --model "${CB_MODEL:?}" \
    --tokenizer "${CB_TOKENIZER:?}" --requests "${CB_REQUESTS:?}" \
    --results "$out" --reference "$reference" "$@" >"$out/$stage.log" 2>&1
  grep -E '^CAPACITY|^METRICS' "$out/$stage.log"
done
python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
result={}
for arm in ("A","B"):
    pair=[json.loads((root/f"{arm}{i}.json").read_text())["timed"] for i in (1,2)]
    duration=sum(row["elapsed"] for row in pair)
    result[arm]=dict(mean_s=duration/2,output_tps=sum(row["output"] for row in pair)/duration,
                     qps=sum(row["requests"] for row in pair)/duration)
result["gain_pct"]=100*(result["B"]["output_tps"]/result["A"]["output_tps"]-1)
(root/"abba.summary").write_text(json.dumps(result,indent=2))
print(result)
PY
