"""sgsetup: bring the sglang python package into the venv (no dependency changes), then report what imports need.
CPU only. Output: results/sgsetup.json
"""
import json, os, re, subprocess, sys, traceback

from roofbench import common as C

VENV = C.DIR + "/venv/bin/python"
ENV = {**os.environ, "UV_INDEX_URL": "https://mirrors.tencent.com/pypi/simple/"}


_SHIM = """SHIM_TEXT = (
    "Minimal stand-in for sgl-kernel in the roof142 venv (NOT the real package)."
    " The sglang Triton fused-MoE path imports only moe_sum_reduce from sgl_kernel on CUDA;"
    " here it is served by sglang's own Triton fallback. Everything else is missing on purpose."
)


def moe_sum_reduce(input, output, routed_scaling_factor):
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import moe_sum_reduce_triton

    return moe_sum_reduce_triton(input, output, routed_scaling_factor)
"""

def uv(*args):
    r = subprocess.run(["/usr/bin/uv", "pip", "install", "--python", VENV, *args], env=ENV, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-1500:]


def main():
    res = {}
    for spec in os.environ.get("ROOF142_SGLANG_SPEC", "sglang").split(","):
        rc, out = uv("--no-deps", spec)
        res["install_" + spec] = {"rc": rc, "tail": out[-500:]}
        print("install", spec, rc, out[-400:], flush=True)
        if rc == 0:
            break
    pins = ["torchvision"] if os.environ.get("ROOF142_PIN") is None else []
    for pin in pins + os.environ.get("ROOF142_PIN", "transformers==5.27.1,tokenizers==0.23.3,safetensors,huggingface-hub==2.7.0").split(";"):
        rc, out = uv("--no-deps", *[a.strip() for a in pin.split(",")])
        res["pin_" + pin[:40]] = {"rc": rc, "tail": out[-300:]}
        print("pin", pin, "rc", rc, out[-200:], flush=True)
    res["pin_transformers"] = {"rc": rc, "tail": out[-300:]}
    print("pin transformers rc", rc, out[-200:], flush=True)
    # sgl-kernel is not on the mirror and not built for this venv; the Triton MoE path only needs moe_sum_reduce from it,
    # for which sglang ships a Triton fallback. Install an explicit, minimal stand-in (never the real package).
    import site
    shim = os.path.join(os.path.dirname(os.path.dirname(VENV)), "lib", "python3.11", "site-packages", "sgl_kernel", "__init__.py")
    if not os.path.exists(shim):
        os.makedirs(os.path.dirname(shim), exist_ok=True)
        with open(shim, "w") as f:
            f.write(_SHIM)
        res["sgl_kernel_shim"] = shim
        print("wrote shim", shim, flush=True)
    need = [
        "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe",
        "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config",
        "sglang.srt.layers.moe.moe_runner.flashinfer_cutlass",
        "sglang.kernels.ops.activation.activation",
        "sglang.kernels.ops.moe.fused_moe_triton_kernels",
    ]
    # never touch the compute stack; everything else that turns up missing is installed with --no-deps, one round at a time
    deny = {"torch", "torchaudio", "vllm", "flashinfer", "sgl_kernel", "triton", "nvidia", "xformers", "deep_gemm",
            "deep_ep", "flash_attn", "cupy", "cuda", "ray", "sglang", "flashinfer_comm", "mooncake", "nixl", "ucx", "hybrid", "quant"}
    name_map = {"yaml": "pyyaml", "cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn", "google": "protobuf",
                "zmq": "pyzmq", "dateutil": "python-dateutil", "attr": "attrs", "fuse": "fusepy", "Crypto": "pycryptodome",
                "jwt": "pyjwt", "OpenSSL": "pyopenssl", "dot_parser": "pydot", "setproctitle": "setproctitle"}
    tried = set()
    for rnd in range(30):
        probe = VENV.replace("roof142/venv/bin/python", "roof142/venv/bin/python")
        code = "import importlib,sys\nfor m in %r:\n    try:\n        importlib.import_module(m); print('OK', m)\n    except ModuleNotFoundError as e:\n        print('MISSING', m, e.name)\n    except Exception as e:\n        print('ERROR', m, type(e).__name__, str(e)[:160])" % need
        r = subprocess.run([VENV, "-c", code], capture_output=True, text=True, cwd=C.DIR + "/bench")
        out = r.stdout + r.stderr[-800:]
        res["probe_round_%d" % rnd] = out
        print("probe round", rnd, "\n" + out, flush=True)
        missing = [m.split()[-1] for m in out.splitlines() if m.startswith("MISSING")]
        if not missing:
            break
        todo = []
        for m in missing:
            top = m.split(".")[0]
            key = name_map.get(top, top)
            if top in deny or key in deny or top.startswith("torch"):
                print("not installing (compute stack)", top, flush=True)
                continue
            if key not in tried:
                todo.append(key)
                tried.add(key)
        if not todo:
            break
        rc, o = uv("--no-deps", *sorted(set(todo)))
        res["deps_round_%d" % rnd] = {"rc": rc, "pkgs": todo, "tail": o[-300:]}
        print("deps", todo, rc, o[-300:], flush=True)
    r = subprocess.run([VENV, "-c", "import importlib.metadata as md; print(md.version('sglang'), md.version('torch'), md.version('flashinfer-python'), md.version('transformers'))"], capture_output=True, text=True, cwd=C.DIR + "/bench")
    res["versions"] = (r.stdout + r.stderr)[-300:]
    os.makedirs(C.DIR + "/results", exist_ok=True)
    with open(C.DIR + "/results/sgsetup.json", "w") as f:
        json.dump(res, f, indent=1)
    print("sgsetup.json written", res["versions"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
