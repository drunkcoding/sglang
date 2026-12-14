"""srcdump: copy FlashInfer python sources needed offline (CPU only, no GPU work)."""
import glob, os, sys

from roofbench import common as C

DIRS = ["fused_moe/cute_dsl/blackwell_sm12x", "fused_moe/cute_dsl", "comm", "jit", "gemm/kernels/cutile", "fused_moe/cutlass_backend"]
FILES = ["fused_moe/cute_dsl_sm12x_moe.py", "fused_moe/__init__.py", "gemm/__init__.py", "gemm/gemm_base.py"]


def main():
    import flashinfer
    base = os.path.dirname(flashinfer.__file__)
    out = C.DIR + "/results/src2"
    os.makedirs(out, exist_ok=True)
    n = 0
    for d in list(DIRS) + ["gemm", "fused_moe", "quantization", "fused_moe/cute_dsl/blackwell_sm12x"]:
        for p in sorted(glob.glob(os.path.join(base, d, "**", "*.py"), recursive=True)):
            if os.path.isfile(p):
                with open(p) as fi, open(os.path.join(out, d.replace("/", "__") + "__" + os.path.basename(p)), "w") as fo:
                    fo.write(fi.read())
                n += 1
    for f in FILES:
        p = os.path.join(base, f)
        if os.path.isfile(p):
            with open(p) as fi, open(os.path.join(out, f.replace("/", "__")), "w") as fo:
                fo.write(fi.read())
            n += 1
    csrc = os.path.join(base, "data", "csrc")
    os.makedirs(C.DIR + "/results/src4", exist_ok=True)
    for p in sorted(glob.glob(os.path.join(csrc, "gemm", "**", "*"), recursive=True)):
        if not os.path.isfile(p) or p.endswith((".o", ".so", ".cubin")):
            continue
        try:
            with open(p, errors="ignore") as fi:
                txt = fi.read()
        except Exception:  # noqa
            continue
        if "mxfp4_nt_groupwise" in txt or ("sm120" in os.path.basename(p).lower() and "grouped" in txt):
            with open(C.DIR + "/results/src4/" + os.path.relpath(p, csrc).replace("/", "__"), "w") as fo:
                fo.write(txt)
            n += 1
    csrc = os.path.join(base, "data", "csrc")
    os.makedirs(C.DIR + "/results/src4", exist_ok=True)
    for p in sorted(glob.glob(os.path.join(csrc, "gemm", "**", "*"), recursive=True)):
        if not os.path.isfile(p) or p.endswith((".o", ".so", ".cubin")):
            continue
        try:
            with open(p, errors="ignore") as fi:
                txt = fi.read()
        except Exception:  # noqa
            continue
        if "mxfp4_nt_groupwise" in txt or ("sm120" in os.path.basename(p).lower() and "grouped" in txt):
            with open(C.DIR + "/results/src4/" + os.path.relpath(p, csrc).replace("/", "__"), "w") as fo:
                fo.write(txt)
            n += 1
    sg = os.path.join(os.path.dirname(base), "sglang")  # site-packages/sglang next to flashinfer
    if os.path.isdir(sg):
        out5 = C.DIR + "/results/src5"
        os.makedirs(out5, exist_ok=True)
        for sub in ("srt/layers/moe/moe_runner/triton_utils", "srt/layers/moe/moe_runner", "srt/layers/moe/fused_moe_triton", "kernels/ops/moe", "kernels/ops/activation", "kernels"):
            for p in sorted(glob.glob(os.path.join(sg, sub, "*.py"))):
                with open(p) as fi, open(os.path.join(out5, os.path.relpath(p, sg).replace("/", "__")), "w") as fo:
                    fo.write(fi.read())
                n += 1
    print("srcdump files", n, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
