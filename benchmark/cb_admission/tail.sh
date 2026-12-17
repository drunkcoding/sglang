#!/usr/bin/env bash
# Run on an isolated TP4 checkout. Install the experiment only in a private copy.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${CB_OUT:?}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -a "$here/../../python" "$tmp/"
export PYTHONPATH="$here:$tmp/python:${PYTHONPATH:-}"
python3 - "$tmp/python/sglang/srt/managers" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
def insert(p, key, text):
    s = p.read_text()
    if s.count(key) != 1:
        raise RuntimeError(f"Scheduler marker changed: {key}")
    s = s.replace(key,text+key)
    compile(s,str(p),"exec")
    p.write_text(s)
insert(root/"scheduler_components/request_list.py","    DEFERRED = enum.auto()", "    TAIL_PARKED = enum.auto()\n")
insert(root/"scheduler.py","        # Read at call time: a PD role switch",'''        if hasattr(self, "_tail_parked"):
            lists[ListKind.TAIL_PARKED] = self._tail_parked
''')
insert(root/"scheduler.py","        restored_qsa = False",'''        from tail_policy import schedule as tail_schedule
        running_batch = tail_schedule(self, running_batch)
''')
PY
for stage in "$@"; do
  case "$stage" in
    off*|A*) export TAIL_ARM=normal ;;
    B*) export TAIL_ARM=delay ;;
    *) exit 2 ;;
  esac
  export TAIL_EVENTS="$out/$stage.events"
  test ! -e "$out/$stage.log"
  echo "BEGIN $stage"
  python3 -u "$here/tail.py" "$stage" >"$out/$stage.log" 2>&1 || { tail -16 "$out/$stage.log" | cut -c1-220; exit 1; }
  grep -E '^PLAN |^RESULT ' "$out/$stage.log"
done
