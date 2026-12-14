"""sweep: calibration on one idle GPU, then 8 workers in parallel (4 configs x 2 replicas on all 8 GPUs).

worker layout: replica r in {0,1} -> physical GPU (i + 4*r), i = index of (model, dtype).
Stage "serial": the same 4 configs one at a time on GPU 0 with the other GPUs idle (parallel-load control).
"""
import json, os, subprocess, sys, time

from roofbench import common as C

CONFIGS = [("dsv41", "bf16"), ("dsv41", "fp8"), ("qwen4", "bf16"), ("qwen4", "fp8")]


def worker_cmd(model, dt, replica, phys):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(phys), ROOF142_PHYS=str(phys))
    cmd = [sys.executable, "-u", "-m", "roofbench.worker", model, dt, replica]
    return cmd, env


def wait(procs, logs):
    rc = {}
    last = 0.0
    while any(p.poll() is None for p in procs.values()):
        time.sleep(20)
        for name, p in procs.items():
            if p.poll() is not None and name not in rc:
                rc[name] = p.returncode
                print("WORKER_EXIT", name, p.returncode, flush=True)
    return {name: p.returncode for name, p in procs.items()}


def run_chunk_set(tag_base, chunk, jobs):
    """jobs: list of (tag, model, dt, replica, phys). One process per job; all start together."""
    procs = {}
    for tag, model, dt, rep, phys in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(phys), ROOF142_PHYS=str(phys))
        cmd = [sys.executable, "-u", "-m", "roofbench.worker", model, dt, str(rep), chunk]
        lf = open(C.DIR + "/logs/worker_%s_%s.log" % (tag, chunk), "w")
        procs[tag] = subprocess.Popen(cmd, cwd=C.DIR + "/bench", env=env, stdout=lf, stderr=subprocess.STDOUT)
    rc = {}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(15)
        for tag, p in procs.items():
            if p.poll() is not None and tag not in rc:
                rc[tag] = p.returncode
                print("WORKER_EXIT", tag, chunk, p.returncode, flush=True)
    for tag in procs:
        with open(C.DIR + "/logs/worker_%s_%s.log" % (tag, chunk)) as fh:
            lines = [l for l in fh.read().splitlines() if "Warning" not in l and "from cutlass" not in l and not l.startswith("  ")]
        print("WORKER_TAIL %s %s rc=%s\n%s" % (tag, chunk, rc.get(tag), "\n".join(lines[-6:])), flush=True)
    return rc


def merge(tag_base, replicas):
    for model, dt in CONFIGS:
        for rep in replicas:
            rows, head = [], None
            for chunk in CHUNKS:
                try:
                    with open(C.DIR + "/results/sweep_%s_%s_r%s_%s.json" % (model, dt, rep, chunk)) as f:
                        d = json.load(f)
                except Exception:  # noqa
                    continue
                head = head or d
                rows += d["rows"]
            if head is None:
                continue
            head["rows"] = sorted(rows, key=lambda r: r["T"])
            head["replica"] = rep
            with open(C.DIR + "/results/sweep_%s_%s_r%s.json" % (model, dt, rep), "w") as f:
                json.dump(head, f)


def serial():
    rc = {}
    for model, dt in CONFIGS:
        tag = "%s_%s" % (model, dt)
        for chunk in CHUNKS:
            r = run_chunk_set(tag, chunk, [(tag, model, dt, "s", 0)])
            rc[tag + "_" + chunk] = r.get(tag, 1)
    merge("", ["s"])
    return 0 if all(v == 0 for v in rc.values()) else 1


def main():
    if sys.argv[1:2] == ["serial"]:
        return serial()
    import roofbench.worker as W
    globals()["CHUNKS"] = W.CHUNKS
    cmd = [sys.executable, "-u", "-m", "roofbench.calib"]
    with open(C.DIR + "/logs/calib.log", "w") as lf:
        p = subprocess.Popen(cmd, cwd=C.DIR + "/bench", env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", ROOF142_PHYS="0"), stdout=lf, stderr=subprocess.STDOUT)
        p.wait()
    print("CALIB_EXIT", p.returncode, flush=True)
    rc = {}
    for chunk in CHUNKS:
        jobs = []
        for i, (model, dt) in enumerate(CONFIGS):
            for rep in (0, 1):
                jobs.append(("%s_%s_r%d" % (model, dt, rep), model, dt, rep, i + 4 * rep))
        r = run_chunk_set("", chunk, jobs)
        rc.update(r)
    merge("", [0, 1])
    return 0 if all(v == 0 for v in rc.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
