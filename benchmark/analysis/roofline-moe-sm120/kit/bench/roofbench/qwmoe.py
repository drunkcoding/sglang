"""qwmoe stage: launch the 8 single-GPU jobs of the Qwen4-35B-A3B MoE backend comparison in parallel and merge.
jobs: TP2 x {triton, flashinfer, flashinfer_minlat, autotune} on GPU0-3, TP4 x same on GPU4-7.
Output: results/qwmoe.json
"""
import json, os, subprocess, sys, time

from roofbench import common as C

JOBS = [(2, "triton", 0), (2, "flashinfer", 1), (2, "flashinfer_minlat", 2), (2, "autotune", 3),
        (4, "triton", 4), (4, "flashinfer", 5), (4, "flashinfer_minlat", 6), (4, "autotune", 7)]


def main():
    procs = {}
    stage = os.environ.get("ROOF142_STAGE", "qwmoe")
    smoke = stage == "qwsmoke"
    only = {"tp2_triton", "tp2_flashinfer"} if smoke else ({"tp2_autotune", "tp4_autotune"} if stage == "qwauto" else None)
    for tp, backend, gpu in (JOBS[:2] if smoke else ([j for j in JOBS if j[1] == "autotune"] if stage == "qwauto" else JOBS)):
        name = "tp%d_%s" % (tp, backend)
        if only and name not in only:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ROOF142_PHYS=str(gpu))
        if smoke:
            env["ROOF142_QW_MGRID"] = "1,8,64,512"
        lf = open(C.DIR + "/logs/qwmoe_%s.log" % name, "w")
        procs[name] = subprocess.Popen([sys.executable, "-u", "-m", "roofbench.qwworker", str(tp), backend], cwd=C.DIR + "/bench", env=env, stdout=lf, stderr=subprocess.STDOUT)
    rc = {}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(20)
        for n, p in procs.items():
            if p.poll() is not None and n not in rc:
                rc[n] = p.returncode
                print("QW_EXIT", n, p.returncode, flush=True)
    res = {"jobs": rc, "results": {}}
    for n in procs:
        try:
            with open(C.DIR + "/results/qwmoe_%s.json" % n) as f:
                res["results"][n] = json.load(f)
        except Exception as e:  # noqa
            res["results"][n] = {"error": repr(e)}
        with open(C.DIR + "/logs/qwmoe_%s.log" % n) as fh:
            lines = [l for l in fh.read().splitlines() if "Warning" not in l and "from cutlass" not in l and not l.startswith("  ")]
        print("QW_TAIL %s rc=%s\n%s" % (n, rc.get(n), "\n".join(lines[-6:])), flush=True)
    with open(C.DIR + "/results/%s.json" % ("qwmoe" if stage == "qwmoe" else stage), "w") as f:
        json.dump(res, f, indent=1)
    print("qwmoe.json written", flush=True)
    return 0 if all(v == 0 for v in rc.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
