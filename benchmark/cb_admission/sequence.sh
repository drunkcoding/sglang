#!/usr/bin/env bash
# Invoke a caller-provided fresh-engine launcher with a stage and optional flags.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
launcher=${1:?provide a launcher}
results=${2:?provide a new results directory}
mkdir "$results"
export CB_RESULTS="$results"
check() {
  local name=$1
  shift
  python3 "$here/compare.py" "$results" "$@" > "$results/$name.summary"
}
"$launcher" check
"$launcher" off1
"$launcher" off2
ref=off1
rc=0
check repeat off1 off2 || rc=$?
if [[ $rc == 0 ]]; then
  "$launcher" B0
  check parity off1 B0 || rc=$?
fi
if [[ $rc != 0 ]]; then
  # Only a token difference warrants the deterministic configuration.
  [[ $rc == 3 ]] || exit "$rc"
  ref=det1
  "$launcher" det1 --deterministic
  "$launcher" det2 --deterministic
  check deterministic det1 det2
  "$launcher" Bdet --deterministic
  check detparity det1 Bdet
fi
for stage in A1 B1 B2 A2; do
  args=("$stage")
  if [[ $ref == det1 ]]; then args+=(--deterministic); fi
  "$launcher" "${args[@]}"
done
check abba "$ref" A1 B1 B2 A2
