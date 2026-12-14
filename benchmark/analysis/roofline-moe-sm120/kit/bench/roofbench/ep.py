"""ep4 / ep8 stage drivers.

ep4: EP4/TP4 = two independent 4-rank groups at once, one per NUMA island (GPU0-3, GPU4-7).
ep8: EP8/TP8 = one 8-rank group across both NUMA islands.
"""
import json, os, subprocess, sys, time

from roofbench import common as C

GROUPS = {"ep4": [[0, 1, 2, 3], [4, 5, 6, 7]], "ep8": [[0, 1, 2, 3, 4, 5, 6, 7]]}
PORTS = {"ep4": [29511, 29512], "ep8": [29521]}


def run_group(stage, g, gpus):
    base = "ep" + stage[2]
    world, port = len(gpus), PORTS[base][g]
    full = os.environ.get("ROOF142_STAGE", stage)
    out = C.DIR + "/results/%s_g%d.json" % (full if full.startswith("eps") else base, g)
    procs = {}
    for r, phys in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(phys), ROOF142_PHYS=str(phys), NCCL_DEBUG="WARN",
                   TORCH_NCCL_ASYNC_ERROR_HANDLING="1")
        env["ROOF142_IPC_TUNE"] = os.environ.get("ROOF142_IPC_TUNE", "0")   # set by the stage: tune the PCIe IPC launch config first
        cmd = [sys.executable, "-u", "-m", "roofbench.eptail" if os.environ.get("ROOF142_STAGE", "").startswith("eps") else "roofbench.eprank", str(world), str(r), str(port), out]
        lf = open(C.DIR + "/logs/%s_g%d_r%d.log" % (stage, g, r), "w")
        procs[r] = subprocess.Popen(cmd, cwd=C.DIR + "/bench", env=env, stdout=lf, stderr=subprocess.STDOUT)
    rc = {}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(20)
        for r, p in procs.items():
            if p.poll() is not None and r not in rc:
                rc[r] = p.returncode
                print("EP_RANK_EXIT", stage, g, r, p.returncode, flush=True)
    for r in procs:
        with open(C.DIR + "/logs/%s_g%d_r%d.log" % (stage, g, r)) as fh:
            lines = [l for l in fh.read().splitlines() if "Warning" not in l and "from cutlass" not in l and not l.startswith("  ")]
        print("EP_RANK_TAIL %s g%d r%d rc=%s\n%s" % (stage, g, r, rc.get(r), "\n".join(lines[-25:])), flush=True)
    return rc


def main():
    stage = os.environ.get("ROOF142_STAGE", "ep8")
    small = stage.startswith("eps")   # eps4 / eps8: small-message IPC vs NCCL only (eptail)
    if small:
        stage = stage.replace("s", "", 1)
    if stage.endswith("t"):   # ep4t / ep8t: same measurement after tuning the PCIe IPC launch config
        os.environ["ROOF142_IPC_TUNE"] = "1"
        stage = stage[:-1]
    if small:
        os.environ["ROOF142_IPC_TUNE"] = "1"
    res = {"stage": stage, "ipc_tuned": os.environ.get("ROOF142_IPC_TUNE") == "1", "groups": []}
    import threading
    rcs, threads = {}, []
    for g, gpus in enumerate(GROUPS[stage]):
        th = threading.Thread(target=run_group, args=(stage, g, gpus), daemon=False)  # the two EP4 groups use disjoint GPUs: run them at once
        th.start()
        threads.append((g, th))
    ok = True
    for g, th in threads:
        th.join()
        try:
            with open(C.DIR + "/results/%s_g%d.json" % (os.environ["ROOF142_STAGE"] if small else stage, g)) as f:
                merged = json.load(f)
            ok = ok and not any("error" in c for c in merged.get("configs", [])) and not merged.get("error")
            res["ipc_tuned"] = bool(merged.get("ipc_tuned", merged.get("tuned")))
            res["groups"].append(merged)
        except Exception as e:  # noqa
            res["groups"].append({"error": repr(e)})
            ok = False
    name = os.environ["ROOF142_STAGE"] if small else stage + ("t" if res["ipc_tuned"] else "")
    with open(C.DIR + "/results/%s.json" % name, "w") as f:
        json.dump(res, f)
    print("ep merged -> results/%s.json" % name, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
