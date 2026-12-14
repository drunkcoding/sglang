#!/usr/bin/env bash
# One-time venv bring-up for roof142 on 22.173.168.142 (system python 3.11 + uv, internal PyPI mirror).
set -uo pipefail
DIR=/data/home/leyangxue/roof142
cd "$DIR"
export UV_INDEX_URL=https://mirrors.tencent.com/pypi/simple/ PIP_INDEX_URL=https://mirrors.tencent.com/pypi/simple/
export PIP_NO_CACHE_DIR=1 UV_NO_PROGRESS=1
echo "== $(date) host=$(hostname) df:"; df -h /data | tail -1
if [ ! -x venv/bin/python ]; then uv venv venv --python /usr/bin/python3 || exit 11; fi
VPY=$DIR/venv/bin/python
$VPY -m ensurepip --upgrade >/dev/null 2>&1 || true
echo "== install torch"
uv pip install --python $VPY torch || exit 12
echo "torch=$($VPY -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))' 2>&1)"
echo "== install flashinfer + deps"
uv pip install --python $VPY flashinfer-python || exit 13
uv pip install --python $VPY nvidia-cuda-nvcc nvidia-cutlass psutil || echo "warn: optional deps incomplete"
$VPY -m pip list 2>/dev/null | grep -iE "^(torch|flashinfer|nvidia-(cuda|cutlass|cublas|nccl)|triton|apache)" 
echo "== env introspection"
$VPY -u -m roofbench.envdump > results/env.json 2> logs/envdump.err; echo "envdump rc=$?"
tail -c 600 logs/envdump.err
echo "== DONE $(date)"
