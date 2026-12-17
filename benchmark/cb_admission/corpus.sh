#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
launcher=${1:?provide a fresh engine launcher}
export CB_RESULTS=${2:?provide a new results directory}
mode=${3:---corpus}
case "$mode" in --sample|--corpus) ;; *) exit 2 ;; esac
mkdir "$CB_RESULTS"
"$launcher" check
run() { "$launcher" "$1" "$mode" --deterministic; }
run det1
run det2
python3 "$here/compare.py" "$CB_RESULTS" det1 det2 > "$CB_RESULTS/repeat.summary"
run Bdet
python3 "$here/compare.py" "$CB_RESULTS" det1 Bdet > "$CB_RESULTS/parity.summary"
for stage in A1 B1 B2 A2; do run "$stage"; done
if [[ $mode == --sample ]]; then
  python3 "$here/compare.py" "$CB_RESULTS" det1 A1 B1 B2 A2 > "$CB_RESULTS/abba.summary"
else
  python3 "$here/corpus.py" "$CB_RESULTS" > "$CB_RESULTS/abba.summary"
fi
