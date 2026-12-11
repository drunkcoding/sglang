#!/usr/bin/env bash
# Publishes branch feat/batchgen-dsv41-ced-offline, creates the Gongfeng MR via local `gf mr create`,
# and creates the tracking Gongfeng Issue (via Gongfeng v3 REST API because @tencent/gongfeng-cli 0.25.3
# implements `gf issue list/show` only and omits `gf issue create`), then verifies with `gf issue show` & `gf mr list`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
GF_BIN="${GF_BIN:-/usr/local/bin/gf}"
REPO_SLUG="${REPO_SLUG:-leyangxue/sglang}"
SOURCE_BRANCH="${SOURCE_BRANCH:-feat/batchgen-dsv41-ced-offline}"
TARGET_BRANCH="${TARGET_BRANCH:-internal/feature-v0.5.22-fork}"

MR_TITLE="[Feat][SM120] BatchGen x DeepSeek-V4.1-Flash CED Offline Temporal Engine + NUMA HiCache + CVE-2026-112269 Fix"
ISSUE_TITLE="[Qualification][host198] DeepSeek-V4.1-Flash CED Temporal Engine & Socket-Local NUMA HiCache ABBA Promotion"

MR_DESC_FILE="$REPO_DIR/docs/gf_mr_description.md"
ISSUE_DESC_FILE="$REPO_DIR/docs/gf_issue_description.md"

if [[ ! -x "$GF_BIN" ]]; then
  echo "ERROR: Gongfeng CLI not found at $GF_BIN" >&2
  exit 1
fi

echo "[1/4] Checking Gongfeng CLI authentication..."
if ! "$GF_BIN" whoami >/dev/null 2>&1; then
  echo "Gongfeng CLI is not logged in inside this shell. Run '$GF_BIN auth login' or export GF_PERSONAL_TOKEN=<token>." >&2
  exit 2
fi
"$GF_BIN" whoami

echo "[2/4] Pushing $SOURCE_BRANCH to origin ($REPO_SLUG)..."
git -C "$REPO_DIR" push -u origin "$SOURCE_BRANCH"

echo "[3/4] Creating Merge Request via '$GF_BIN mr create'..."
"$GF_BIN" mr create \
  -R "$REPO_SLUG" \
  -s "$SOURCE_BRANCH" \
  -T "$TARGET_BRANCH" \
  -t "$MR_TITLE" \
  -d "$(cat "$MR_DESC_FILE")"

echo "[4/4] Creating Tracking Issue on git.woa.com ($REPO_SLUG)..."
# Note: @tencent/gongfeng-cli v0.25.3 provides `gf issue list` and `gf issue show` (no `gf issue create`).
# Resolve token from GF_PERSONAL_TOKEN / GF_TOKEN or ~/.local/share/gf config to POST /api/v3/projects/:id/issues,
# then inspect the created issue via `$GF_BIN issue show`.
TOKEN="${GF_PERSONAL_TOKEN:-${GF_TOKEN:-}}"
if [[ -z "$TOKEN" ]]; then
  TOKEN="$(python3 - <<'PY'
import json, os, pathlib
for root in [
    pathlib.Path.home() / ".local/share/gf",
    pathlib.Path.home() / ".config/gf",
    pathlib.Path.home() / "Library/Application Support/gf",
]:
    if root.exists():
        for f in root.rglob("*.json"):
            try:
                txt = f.read_text()
                data = json.loads(txt)
                for k in ("personalToken", "accessToken", "token", "private_token"):
                    if isinstance(data, dict) and data.get(k):
                        print(data[k])
                        raise SystemExit(0)
            except SystemExit:
                raise
            except Exception:
                pass
PY
)"
fi

if [[ -n "$TOKEN" ]]; then
  ENCODED_REPO="${REPO_SLUG//\//%2F}"
  ISSUE_JSON="$(python3 -c '
import json, pathlib, sys
print(json.dumps({"title": sys.argv[1], "description": pathlib.Path(sys.argv[2]).read_text()}))
' "$ISSUE_TITLE" "$ISSUE_DESC_FILE")"
  RESP="$(curl -fsSL -X POST "https://git.woa.com/api/v3/projects/${ENCODED_REPO}/issues" \
    -H "PRIVATE-TOKEN: ${TOKEN}" \
    -H "Authorization: Bearer ${TOKEN}" \
    -H "Content-Type: application/json" \
    -d "$ISSUE_JSON")"
  ISSUE_IID="$(python3 -c 'import json, sys; d=json.loads(sys.argv[1]); print(d.get("iid") or d.get("id") or "")' "$RESP")"
  echo "Created Issue #$ISSUE_IID"
  if [[ -n "$ISSUE_IID" ]]; then
    "$GF_BIN" issue show "$ISSUE_IID" || true
  fi
else
  echo "WARN: Could not extract raw API token for REST issue POST; listing current issues via '$GF_BIN issue list':"
  "$GF_BIN" issue list || true
fi

echo "=== Active Merge Requests ($GF_BIN mr list) ==="
"$GF_BIN" mr list -R "$REPO_SLUG" || true
