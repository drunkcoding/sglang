"""numa: host-memory -> GPU reads from NUMA node 0 vs node 1, for every GPU (simulates per-layer expert/engram reads
from host DRAM and the benefit of replicating the buffer on both NUMA nodes).

Parent = stage: gathers host facts, then runs
  solo       : one GPU at a time, each reading from node 0 and from node 1
  concurrent : all 8 GPUs at once, all reading from node 0 (wave 1) then node 1 (wave 2)
Worker (this module with args <gpu> <node> [tag]) pins itself to CPUs of <node>, allocates pinned host memory there
(first touch), verifies the page placement in /proc/self/numa_maps and measures H2D copy bandwidth per size.
Output: results/numa.json
"""
import json, os, re, resource, subprocess, sys, time, traceback

from roofbench import common as C

SIZES = [16, 64, 256, 1024, 2048, 4096]          # MiB
CONCcurrent_SIZES = [256, 1024, 4096]


def node_cpus(n):
    with open("/sys/devices/system/node/node%d/cpulist" % n) as f:
        out = []
        for part in f.read().strip().split(","):
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
    return out


def worker(gpu, node, tag):
    import torch
    cpus = node_cpus(node)
    os.sched_setaffinity(0, cpus)                   # allocation thread runs on the node -> first touch lands there
    n = int(os.environ.get("ROOF142_NUMA_MAX_MIB", "4096"))
    res = {"gpu": gpu, "node": node, "tag": tag, "numa_nodes": sorted(os.listdir("/sys/devices/system/node"))}
    src = torch.empty(n << 20, dtype=torch.uint8, pin_memory=True)
    src.fill_(1)                                    # touch every page from this node's CPU
    ptr = src.data_ptr()
    best = None
    with open("/proc/self/numa_maps") as f:
        for line in f:
            start = int(line.split()[0], 16)
            if start <= ptr and (best is None or start > best[0]):
                best = (start, line)
    res["numa_maps"] = best[1].strip()[:200]
    res["placement"] = dict(re.findall(r"N(\d+)=(\d+)", best[1]))
    dev = torch.device("cuda:0")
    for mb in SIZES:
        if mb > n:
            continue
        dst = torch.empty(mb << 20, dtype=torch.uint8, device=dev)
        nbytes = mb << 20
        reps = 8 if mb >= 1024 else 20
        ts = []
        for i in range(reps + 2):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            torch.cuda.synchronize()
            e0.record()
            dst.copy_(src[:nbytes], non_blocking=True)
            e1.record()
            torch.cuda.synchronize()
            if i >= 2:
                ts.append(e0.elapsed_time(e1))
        ts.sort()
        res[mb] = {"ms_med": round(ts[len(ts) // 2], 4), "GBps": round(nbytes / (ts[len(ts) // 2] * 1e-3) / 1e9, 2), "ms_min": round(ts[0], 4)}
        del dst
    print("NUMA_WORKER " + json.dumps(res), flush=True)


def facts():
    out = {}
    for name, cmd in (("topo", ["nvidia-smi", "topo", "-m"]), ("pcie", ["nvidia-smi", "--query-gpu=index,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max", "--format=csv"]),
                      ("numactl", ["numactl", "-H"]), ("lscpu", ["lscpu"]), ("cdp", ["cat", "/proc/cmdline"])):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            out[name] = (r.stdout or r.stderr)[:6000]
        except Exception as e:  # noqa
            out[name] = repr(e)
    nodes = {}
    for nd in sorted(os.listdir("/sys/devices/system/node")):
        if not nd.startswith("node") or not nd[4:].isdigit():
            continue
        with open("/sys/devices/system/node/%s/meminfo" % nd) as f:
            mi = dict(re.findall(r"(Mem\w+)\s*:\s*(\d+)", f.read()))
        nodes[nd] = mi
    out["node_meminfo"] = nodes
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    out["memlock_limit_bytes"] = [soft, hard]
    return out


def run_wave(jobs, results, max_sec):
    procs = {}
    for gpu, node, tag in jobs:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ROOF142_PHYS=str(gpu))
        lf = open(C.DIR + "/logs/numa_g%d_n%d_%s.log" % (gpu, node, tag), "w")
        p = subprocess.Popen([sys.executable, "-u", "-m", "roofbench.numa", "--worker", str(gpu), str(node), tag], cwd=C.DIR + "/bench", env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs[(gpu, node, tag)] = (p, lf)
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs.values()) and time.time() - t0 < max_sec:
        time.sleep(5)
    for key, (p, lf) in procs.items():
        if p.poll() is None:
            p.kill()
        lf.close()
        try:
            with open(C.DIR + "/logs/numa_g%d_n%d_%s.log" % key) as f:
                lines = [l for l in f.read().splitlines() if l.startswith("NUMA_WORKER")]
            results["g%d_n%d_%s" % key] = json.loads(lines[-1][len("NUMA_WORKER "):]) if lines else {"error": "no output"}
            if not lines:
                with open(C.DIR + "/logs/numa_g%d_n%d_%s.log" % key) as f:
                    results["g%d_n%d_%s" % key] = {"error": f.read()[-600:]}
        except Exception as e:  # noqa
            results["g%d_n%d_%s" % key] = {"error": repr(e)}


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "--worker":   # the stage driver passes the stage name as argv[1]
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        return 0
    res = {"facts": facts()}
    print("NUMA facts", json.dumps(res["facts"])[:1500], flush=True)
    results = {}
    max_mb = int(os.environ.get("ROOF142_NUMA_MAX_MIB", "4096"))
    solo = [(g, n, "solo") for g in range(8) for n in (0, 1)]
    run_wave(solo[:1], results, 300)                  # probe one worker first: if pinned allocation fails, stop early
    first = results.get("g0_n0_solo", {})
    if "error" in first:
        res["results"] = results
        json.dump(res, open(C.DIR + "/results/numa.json", "w"), indent=1)
        print("first worker failed", first, flush=True)
        return 1
    for job in solo[1:]:                             # one GPU at a time
        run_wave([job], results, 300)
    conc = []
    for n in (0, 1):
        wave = [(g, n, "conc") for g in range(8)]
        run_wave(wave, results, 600)
        conc += wave
    res["results"] = results
    json.dump(res, open(C.DIR + "/results/numa.json", "w"), indent=1)
    print("numa.json written", len(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
