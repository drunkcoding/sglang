#!/usr/bin/env bash
# Fixed-verb controller for the expert / grouped-GEMM / EP roofline sweep (roof142).
# The approved command text is always `bash <this file> <verb>`; all variability lives in
# active-config.json and in the roofbench package. Only touches files/processes under $DIR.
set -uo pipefail
DIR=/data/home/leyangxue/roof142
VERB="${1:-}"
T=roof142
VPY=$DIR/venv/bin/python
stage() { /usr/bin/python3 -c "import json,sys;s=json.load(open('$DIR/active-config.json'))['stage'];sys.exit(0 if s and all(c.isalnum() or c=='_' for c in s) and s[0].isalpha() else 1)" && /usr/bin/python3 -c "import json;print(json.load(open('$DIR/active-config.json'))['stage'])"; }
case "$VERB" in
  guard)
    n="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | tr -dc '0-9')"
    echo "${n:-0}"
    ;;
  probe)
    printf '__WB_MACHINE_ID='; cat /etc/machine-id
    nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits
    ;;
  setup)
    mkdir -p "$DIR/logs" "$DIR/run" "$DIR/results"
    if [ -f "$DIR/run/setup.rc" ]; then echo "setup already finished rc=$(cat "$DIR/run/setup.rc")"; exit 0; fi
    setsid nohup bash -c "bash $DIR/host-setup.sh > $DIR/logs/setup.log 2>&1 < /dev/null; echo \$? > $DIR/run/setup.rc" > /dev/null 2>&1 < /dev/null &
    echo $! > "$DIR/run/setup.pid"
    echo "setup started pid=$(cat "$DIR/run/setup.pid")"
    ;;
  run)
    S="$(stage)" || { echo "bad stage in active-config.json" >&2; exit 2; }
    mkdir -p "$DIR/logs" "$DIR/run" "$DIR/results"
    if [ -f "$DIR/run/$S.rc" ]; then rm -f "$DIR/run/$S.rc"; fi
    PY=$VPY; [ -x "$PY" ] || PY=/usr/bin/python3
    cd "$DIR/bench"
    setsid nohup bash -c "$PY -u -m roofbench.driver $S > $DIR/logs/$S.log 2>&1 < /dev/null; echo \$? > $DIR/run/$S.rc" > /dev/null 2>&1 < /dev/null &
    echo $! > "$DIR/run/$S.pid"
    echo "stage $S started pid=$(cat "$DIR/run/$S.pid")"
    ;;
  status)
    S="$(stage)" || { echo "__WB_J${T}_STATE=lost"; echo "bad stage"; exit 2; }
    TG="$(/usr/bin/python3 -c "import json;print(json.load(open('$DIR/active-config.json')).get('tag','roof142'))" 2>/dev/null | tr -dc 'A-Za-z0-9')"
    TG="${TG:-$T}"
    if [ -f "$DIR/run/$S.rc" ]; then
      RC="$(tr -dc '0-9' < "$DIR/run/$S.rc")"; RC="${RC:-1}"
      echo "__WB_J${TG}_STATE=done"; echo "__WB_J${TG}_EXIT=$RC"
    elif [ -f "$DIR/run/$S.pid" ] && kill -0 "$(cat "$DIR/run/$S.pid")" 2>/dev/null; then
      echo "__WB_J${TG}_STATE=running"
    else
      echo "__WB_J${TG}_STATE=lost"
    fi
    ;;
  tail)
    S="$(stage)" || exit 2
    echo "=== $S rc=$(cat "$DIR/run/$S.rc" 2>/dev/null || echo none)"; tail -n "${2:-40}" "$DIR/logs/$S.log" 2>&1; echo "__END_TAIL__"
    ;;
  stop)
    for f in "$DIR"/run/*.pid; do [ -f "$f" ] || continue; p="$(cat "$f")"; kill "$p" 2>/dev/null && echo "stopped $f $p"; done
    ;;
  pack)
    cd "$DIR" && tar czf "$DIR/results.tgz" results logs run && ls -l "$DIR/results.tgz"
    ;;
  *)
    echo "usage: ctl.sh {guard|probe|setup|run|status|tail|stop|pack}" >&2; exit 2
    ;;
esac
