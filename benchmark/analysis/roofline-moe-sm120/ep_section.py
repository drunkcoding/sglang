"""EP sections of the roofline report: isolated EP communication ops, ping-pong latency, latency hiding."""
import csv, json

I = 8  # iterations per overlap timing


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa
        return None


def ep_section(data, html, summary, outd, chart, MODELS, COLORS):
    fmt = lambda v: "%.4f" % v if isinstance(v, (int, float)) else "—"
    rows_csv = []
    def ipc_ratio(recs, key="ipc_allreduce", ref="nccl_allreduce"):
        v = [(r[ref]["ms"], r[key]["ms"]) for r in recs if isinstance(r.get(key), dict) and "ms" in r[key] and isinstance(r.get(ref), dict)]
        return ["%.2f×" % (b / a) for a, b in v] if v else []

    for stage, label, glabel in (("ep4", "EP4 / TP4", ["GPU0-3（同一 NUMA）", "GPU4-7（同一 NUMA）"]), ("ep8", "EP8 / TP8", ["GPU0-7（跨两个 NUMA）"])):
        d = load("%s/results/%s.json" % (data, stage + "t"))   # tuned IPC if available
        tuned = bool(d and d.get("ipc_tuned"))
        if not d or not d.get("groups"):
            d = load("%s/results/%s.json" % (data, stage))
        if not d or not d.get("groups"):
            continue
        summary[stage] = d
        u = load("%s/results/%s.json" % (data, stage))   # untuned (seed config) run for comparison
        if u and u.get("groups"):
            summary[stage + "_untuned"] = u
        html.append("<h2>2. %s：隔离的 EP 通信操作与延迟隐藏</h2>" % label)
        html.append("<p>每个 rank 持有 E/ep 个本地 expert。T = token/expert；N = T·E/k 个 token 在每个 rank 上都有；"
                    "R = E·T/ep 是每个 rank 收发的 token-expert 行数。NCCL 2.30.7；PCIe IPC 用 FlashInfer 的 PcieIpcAllReduceWorkspace / AllGather / ReduceScatter（%s）。"
                    "时延 = 各 rank 本地中位数，再取 rank 间最大值。</p>" % ("已先对每个 hidden 调 tune，再用调优后的配置测" if tuned else "未调 tune，种子配置"))
        if u and tuned:
            html.append("<p>IPC / NCCL all-reduce 时延比（按 T=1,4,16,64,256 顺序）：调优后 %s；调优前（种子配置）%s。</p>" % (
                ipc_ratio(d["groups"][0]["configs"][0]["ops"]), ipc_ratio(u["groups"][0]["configs"][0]["ops"])))
        for gi, g in enumerate(d["groups"]):
            if not g.get("configs"):
                continue
            html.append("<h3>%s · %s</h3>" % (label, glabel[gi] if gi < len(glabel) else "group %d" % gi))
            for cfg in g["configs"]:
                m = MODELS[cfg["model"]]
                if not cfg.get("ops"):
                    html.append("<p>%s · %s：失败（%s）</p>" % (m["label"], cfg["dtype"], str(cfg.get("error"))[-300:]))
                    continue
                html.append("<h4>%s · %s（每个 rank %d 个本地 expert）</h4>" % (m["label"], cfg["dtype"], cfg["local_experts"]))
                ops = cfg["ops"]
                ms = lambda rec, name: (rec.get(name) or {}).get("ms")
                ser = [dict(name="NCCL all-reduce（N×d bf16）", pts=[(r["T"], ms(r, "nccl_allreduce")) for r in ops if ms(r, "nccl_allreduce")], color=COLORS["nccl"]),
                       dict(name="PCIe IPC all-reduce", pts=[(r["T"], ms(r, "ipc_allreduce")) for r in ops if ms(r, "ipc_allreduce")], color=COLORS["ipc"]),
                       dict(name="NCCL all-to-all 分发（R×d bf16）", pts=[(r["T"], ms(r, "nccl_a2a_bf16")) for r in ops if ms(r, "nccl_a2a_bf16")], color=COLORS["comm"]),
                       dict(name="NCCL all-to-all 分发（R×d fp8）", pts=[(r["T"], ms(r, "nccl_a2a_fp8")) for r in ops if ms(r, "nccl_a2a_fp8")], color="#ca8a04"),
                       dict(name="NCCL all-gather", pts=[(r["T"], ms(r, "nccl_allgather")) for r in ops if ms(r, "nccl_allgather")], color=COLORS["compute"]),
                       dict(name="PCIe IPC all-gather", pts=[(r["T"], ms(r, "ipc_allgather")) for r in ops if ms(r, "ipc_allgather")], color="#a78bfa"),
                       dict(name="NCCL reduce-scatter", pts=[(r["T"], ms(r, "nccl_reduce_scatter")) for r in ops if ms(r, "nccl_reduce_scatter")], color=COLORS["serial"]),
                       dict(name="PCIe IPC reduce-scatter", pts=[(r["T"], ms(r, "ipc_reduce_scatter")) for r in ops if ms(r, "ipc_reduce_scatter")], color="#64748b")]
                ser = [x for x in ser if x["pts"]]
                html.append(chart(ser, "T（token/expert）", "集合通信时延 (ms)", width=760, height=420))
                html.append("<table><tr><th>T</th><th>N (token)</th><th>R (行)</th><th>all-reduce NCCL ms</th><th>all-reduce IPC ms</th><th>IPC/NCCL</th>"
                            "<th>a2a bf16 ms</th><th>a2a fp8 ms</th><th>all-gather NCCL / IPC ms</th><th>reduce-scatter NCCL / IPC ms</th></tr>")
                names = ("nccl_allreduce", "ipc_allreduce", "nccl_a2a_bf16", "nccl_a2a_fp8", "nccl_allgather", "ipc_allgather", "nccl_reduce_scatter", "ipc_reduce_scatter")
                for r in ops:
                    v = {n: ms(r, n) for n in names}
                    ratio = (v["ipc_allreduce"] / v["nccl_allreduce"]) if v["ipc_allreduce"] and v["nccl_allreduce"] else None
                    html.append("<tr><td>%d</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s / %s</td><td>%s / %s</td></tr>" % (
                        r["T"], r["N"], r["R"], fmt(v["nccl_allreduce"]), fmt(v["ipc_allreduce"]), ("%.2f×" % ratio) if ratio else "—", fmt(v["nccl_a2a_bf16"]), fmt(v["nccl_a2a_fp8"]),
                        fmt(v["nccl_allgather"]), fmt(v["ipc_allgather"]), fmt(v["nccl_reduce_scatter"]), fmt(v["ipc_reduce_scatter"])))
                html.append("</table>")
                if cfg.get("pingpong"):
                    html.append("<h5>两 rank ping-pong 往返（单程 = 往返 / 2）</h5><table><tr><th>rank 对</th><th>行数（×d）</th><th>字节</th><th>往返 ms</th><th>单程 µs</th></tr>")
                    for p in cfg["pingpong"]:
                        html.append("<tr><td>%s（rank %s）</td><td>%d</td><td>%d</td><td>%.4f</td><td>%.1f</td></tr>" % (p["pair"], p["ranks"], p["rows"], p["bytes"], p["rtt_ms"], p["oneway_us"]))
                    html.append("</table>")
                ov = [o for o in cfg.get("overlap") or [] if all(isinstance(o.get(k), dict) and "ms" in o[k] for k in ("compute_only", "comm_only", "serial", "overlapped"))]
                for impl, cname, icol in (("nccl", "NCCL all-reduce", COLORS["nccl"]), ("ipc", "PCIe IPC all-reduce", COLORS["ipc"])):
                    sub = [o for o in ov if o["impl"] == impl]
                    if not sub:
                        continue
                    ser = [dict(name="只做计算（本地 expert 的 grouped GEMM）", pts=[(o["Tb"], o["compute_only"]["ms"] / I) for o in sub], color=COLORS["compute"]),
                           dict(name="只做通信：" + cname, pts=[(o["Tb"], o["comm_only"]["ms"] / I) for o in sub], color=icol),
                           dict(name="串行：计算后通信", pts=[(o["Tb"], o["serial"]["ms"] / I) for o in sub], color=COLORS["serial"]),
                           dict(name="双缓冲重叠（ping-pong）", pts=[(o["Tb"], o["overlapped"]["ms"] / I) for o in sub], color=COLORS["overlap"])]
                    html.append("<h5>延迟隐藏 ping-pong：%s，通信放在第二条 CUDA stream</h5>" % cname)
                    html.append(chart(ser, "每个微桶的 token/expert（Tb）", "每轮 ms（计算一个微桶 ∥ 通信另一个微桶）", width=760, height=420))
                    html.append("<table><tr><th>微桶 token/expert</th><th>桶数</th><th>每桶通信字节</th><th>计算 ms</th><th>通信 ms</th><th>串行 ms</th><th>重叠 ms</th><th>理想 = max(计算, 通信)</th><th>暴露的通信 ms</th><th>隐藏率</th></tr>")
                    for o in sub:
                        C, X, S_, O_ = (o[k]["ms"] / I for k in ("compute_only", "comm_only", "serial", "overlapped"))
                        ideal = max(C, X)
                        hide = (S_ - O_) / (S_ - ideal) if S_ > ideal else 0.0
                        html.append("<tr><td>%d</td><td>%d</td><td>%d</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%.4f</td><td>%.0f%%</td></tr>" % (
                            o["Tb"], o["nb"], o["comm_bytes_algebraic"], C, X, S_, O_, ideal, max(0.0, O_ - C), hide * 100))
                        rows_csv.append([stage, gi, cfg["model"], cfg["dtype"], impl, o["Tb"], o["nb"], round(C, 6), round(X, 6), round(S_, 6), round(O_, 6), round(max(0, O_ - C), 6), round(hide, 3)])
                    html.append("</table>")
    with open(outd + "/ep_overlap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "group", "model", "dtype", "comm_impl", "tokens_per_bucket", "buckets", "compute_ms", "comm_ms", "serial_ms", "overlapped_ms", "exposed_ms", "hiding_eff"])
        w.writerows(rows_csv)
    html.append("</body></html>")
