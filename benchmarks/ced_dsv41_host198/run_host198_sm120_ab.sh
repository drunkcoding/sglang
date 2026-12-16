#!/usr/bin/env bash
# Reproducible host198 (Dual EPYC 9965 + 8x RTX PRO 5000 72GB SM120) A/B Runner
# Runs Arm A (Baseline V4 1630 B/tok), Arm B (Full-Stack V41_FP4 890 B/tok),
# and Arm C (CED Temporal Phase-Switching + V41_FP4 + Zero-D2H VMM Swap).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${OUT_DIR:-/tmp/host198_dsv41_ced_ab_results}"
MODEL_PATH="${MODEL_PATH:-/models/DeepSeek-V4.1-Flash-1017}"
NUM_REQUESTS="${NUM_REQUESTS:-2048}"
PROMPT_LEN="${PROMPT_LEN:-4096}"
OUTPUT_LEN="${OUTPUT_LEN:-512}"
HOST_KV_GIB="${HOST_KV_GIB:-128}"
RUN_MODE="dry-run"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --live)
      RUN_MODE="live"
      shift
      ;;
    --dry-run)
      RUN_MODE="dry-run"
      shift
      ;;
    --model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --num-requests)
      NUM_REQUESTS="$2"
      shift 2
      ;;
    --prompt-len)
      PROMPT_LEN="$2"
      shift 2
      ;;
    --output-len)
      OUTPUT_LEN="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$OUT_DIR"

# CVE-2026-112269 hardening defaults for any disaggregated/Mooncake helper sockets
export SGLANG_DISAGG_ZMQ_BIND_HOST="${SGLANG_DISAGG_ZMQ_BIND_HOST:-127.0.0.1}"
if [[ -z "${SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN:-}" ]]; then
  export SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
fi
export SGLANG_MOONCAKE_MAX_ZMQ_MSG_BYTES="${SGLANG_MOONCAKE_MAX_ZMQ_MSG_BYTES:-4194304}"
export SGLANG_MOONCAKE_ZMQ_RCVHWM="${SGLANG_MOONCAKE_ZMQ_RCVHWM:-2048}"

if [[ "$RUN_MODE" == "dry-run" ]]; then
  echo "[host198-ab] Running calibrated mock-sim + analytical A/B suite..."
  python3 "$SCRIPT_DIR/bench_host198_dsv41_ced_vs_baseline.py" \
    --mode mock-sim \
    --num-requests "$NUM_REQUESTS" \
    --prompt-len "$PROMPT_LEN" \
    --output-len "$OUTPUT_LEN" \
    --host-kv-gib "$HOST_KV_GIB" \
    --output-json "$OUT_DIR/host198_ab_mock_sim.json"
  exit 0
fi

# Live host198 8x RTX PRO 5000 72GB Blackwell (SM120) execution
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export SGLANG_NUMA_BIND_V2="${SGLANG_NUMA_BIND_V2:-1}"
export SGLANG_HICACHE_NUMA_LOCAL="${SGLANG_HICACHE_NUMA_LOCAL:-1}"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[host198-ab] Detected GPU topology:"
  nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
fi

PYTHONPATH="$ROOT_DIR/python:${PYTHONPATH:-}" \
python3 "$SCRIPT_DIR/bench_host198_dsv41_ced_vs_baseline.py" \
  --mode live-engine \
  --model-path "$MODEL_PATH" \
  --num-requests "$NUM_REQUESTS" \
  --prompt-len "$PROMPT_LEN" \
  --output-len "$OUTPUT_LEN" \
  --host-kv-gib "$HOST_KV_GIB" \
  --output-json "$OUT_DIR/host198_ab_live_sm120.json"

NUMA_AUDIT="${NUMA_AUDIT:-/Users/xly/Documents/MoEWithCPU/tools/numa_audit/numa_audit.py}"
if [[ -f "$NUMA_AUDIT" ]]; then
  echo "[host198-ab] MoEWithCPU numa_audit.py ready at $NUMA_AUDIT (use --watch 10 --strict during live daemon runs)"
fi
