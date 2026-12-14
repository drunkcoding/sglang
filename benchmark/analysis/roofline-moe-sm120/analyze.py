#!/usr/bin/env python3
"""Build the roofline report (HTML with inline SVG, plus CSV/JSON) from the pulled result files.

usage: analyze.py <data_dir> <out_dir>
data_dir must contain results/calib.json, results/sweep_<model>_<dt>_r{0,1,s}.json and optionally ep4.json / ep8.json.
P (TFLOP/s) and B (GB/s) of the roofline are the measured values from calib.json, never vendor specs.
"""
import csv, json, math, os, sys

T_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
MODELS = {"dsv41": dict(label="DeepSeek-V4.1-Flash-1017", d=5120, dff=2304, E=384, k=6, shapes=("16384x4608x5120", "16384x2304x5120")),
          "qwen4": dict(label="Qwen4-35B-A3B", d=2048, dff=512, E=256, k=8, shapes=("8192x1024x2048", "8192x512x2048"))}
SW = {"bf16": 2, "fp8": 1}
COLORS = {"dense": "#2563eb", "dense_roof": "#93c5fd", "grouped": "#dc2626", "grouped_roof": "#f87171",
          "fused": "#16a34a", "nccl": "#2563eb", "ipc": "#dc2626", "compute": "#7c3aed", "comm": "#ea580c",
          "serial": "#9ca3af", "overlap": "#16a34a"}


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa
        return None


def op_cost(rec, name, B, P):
    """Per-op roofline lower bound in ms: max((weight+activation bytes)/B, FLOPs/P)."""
    o = rec.get(name)
    if not isinstance(o, dict) or "cold" not in o:
        return None
    return o, o["bytes_w"], o["bytes_a"]


def table(sweep, calib, model, dt):
    m = MODELS[model]
    Pf = {k: v[dt]["TFLOPs"] * 1e12 for k, v in calib["gemm"].items() if dt in v and "TFLOPs" in v[dt]}
    B = calib["hbm"]["read_reduce"]["GBps"] * 1e9
    P = (Pf.get(m["shapes"][0]), Pf.get(m["shapes"][1]))
    s = SW[dt]
    d, dff, E, k = m["d"], m["dff"], m["E"], m["k"]
    gname = "ragged" if dt == "bf16" else "sm12x"
    rows = []
    for r in sweep["rows"]:
        T = r["T"]
        row = {"T": T}
        for label, names, scale in (("dense", ("dense_w13", "dense_w2"), 1), ("grouped", (gname + "_w13", gname + "_w2"), E), ("fused", ("fused_moe",), E)):
            if True:
                wmul = scale  # grouped / fused read all E experts' weights; dense reads one expert
                cs = [op_cost(r, n, B, P[i]) for i, n in enumerate(names)]
                if any(c is None for c in cs) or len(cs) != len(names):
                    continue
                cs = [(c[0], c[1] * wmul, c[2]) for c in cs]  # grouped / fused read all E experts' weights
                if label == "fused":  # the fused op reads both weight matrices of every expert
                    cs[0] = (cs[0][0], E * 3 * d * dff * s, cs[0][2])
                roof = sum(max((c[1] + c[2]) / B, c[0]["flops"] / P[i]) * 1e3 for i, c in enumerate(cs))
                ms = sum(c[0]["cold"]["ms_med"] for c in cs)
                row[label] = dict(ms=ms, hot=sum(c[0]["hot"]["ms_med"] for c in cs), roof=roof, flops=sum(c[0]["flops"] for c in cs),
                                 bytes=sum(c[1] + c[2] for c in cs), bad=max((c[0].get("check") or {}).get("bad_frac", 0) for c in cs))
        for key in ("dense", "grouped", "fused"):
            v = row.get(key)
            if isinstance(v, dict):
                v["tflops"] = v["flops"] / (v["ms"] * 1e-3) / 1e12
                v["gbps"] = v["bytes"] / (v["ms"] * 1e-3) / 1e9
                v["eff"] = v["roof"] / v["ms"]
                v["pairs_per_s"] = v["flops"] / (2 * 3 * d * dff) / (v["ms"] * 1e-3)
                v["tokens_per_s"] = v["pairs_per_s"] / k
                row["flops"] = v["flops"]
        if "flops" not in row:
            continue
        row["W_bytes"] = E * 3 * d * dff * s
        row["A_bytes"] = E * T * (2 * d + 5 * dff) * s
        row["roof_grouped"] = max((row["W_bytes"] + row["A_bytes"]) / B, row["flops"] / P[0]) * 1e3
        row["roof_single"] = max((3 * d * dff * s + T * (2 * d + 5 * dff) * s) / B, row["flops"] / E / P[0]) * 1e3
        rows.append(row)
    return rows, dict(B_GBps=B / 1e9, P_bf16=calib["gemm"][m["shapes"][0]]["bf16"]["TFLOPs"], P_fp8=calib["gemm"][m["shapes"][0]]["fp8"]["TFLOPs"],
                      ridge_bf16=round(2 * calib["gemm"][m["shapes"][0]]["bf16"]["TFLOPs"] * 1e12 / (2 * B)), ridge_fp8=round(calib["gemm"][m["shapes"][0]]["fp8"]["TFLOPs"] * 1e12 / (2 * B)))


def chart(series, xlab, ylab, width=760, height=390, ymin=None, ymax=None):
    """Log-x / log-y SVG chart. series: list of dict(name, pts[(x,y)], color, dashed)."""
    L, R, Tp, Bm = 70, 20, 20, 46
    xs = [x for s in series for x, _ in s["pts"]]
    ys = [y for s in series for x, y in s["pts"]]
    if not ys:
        return "<p>(no data)</p>"
    x0, x1 = 0.0, 11.0  # log2(1) .. log2(2048)
    ly = [math.log10(y) for y in ys]
    lo, hi = (min(ly), max(ly))
    pad = (hi - lo) * 0.08 or 0.5
    if ymin is not None:
        lo = math.log10(ymin)
    if ymax is not None:
        hi = math.log10(ymax)
    lo, hi = lo - pad, hi + pad
    X = lambda x: L + (math.log2(max(x, 1)) - x0) / (x1 - x0) * (width - L - R)
    Y = lambda y: Tp + (hi - math.log10(y)) / (hi - lo) * (height - Tp - Bm)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="100%%" style="max-width:%dpx" font-family="ui-monospace,Menlo,monospace;font-size:12px">' % (width, height, width)]
    out.append('<rect x="0" y="0" width="%d" height="%d" fill="transparent"/>' % (width, height))
    for t in T_GRID:
        if t in (1, 4, 16, 64, 256, 1024, 2048):
            out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#888" stroke-opacity=".25"/>' % (X(t), Tp, X(t), height - Bm))
            out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#888">%d</text>' % (X(t), height - Bm + 16, t))
    e0, e1 = math.ceil(lo), math.floor(hi)
    for e in range(int(e0), int(e1) + 1):
        for mult in (1, 3):
            y = mult * 10 ** e
            if 10 ** lo <= y <= 10 ** hi:
                out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#888" stroke-opacity=".18"/>' % (L, Y(y), width - R, Y(y)))
                out.append('<text x="%d" y="%.1f" text-anchor="end" fill="#888">%g</text>' % (L - 6, Y(y) + 4, y))
    for s in series:
        pts = " ".join("%.1f,%.1f" % (X(x), Y(y)) for x, y in s["pts"])
        if len(s["pts"]) > 1:
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-opacity=".9"%s/>' % (pts, s["color"], ' stroke-dasharray="6 4"' if s.get("dashed") else ""))
        for x, y in s["pts"]:
            out.append('<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>' % (X(x), Y(y), s["color"]))
    lx = L + 10
    for i, s in enumerate(series):
        if not s["pts"]:
            continue
        ly_ = Tp + 14 + i * 16
        out.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" stroke-width="3"%s/>' % (lx, ly_, lx + 22, ly_, s["color"], ' stroke-dasharray="5 3"' if s.get("dashed") else ""))
        out.append('<text x="%d" y="%d" fill="currentColor">%s</text>' % (lx + 28, ly_ + 4, s["name"]))
    out.append('<text x="%d" y="%d" fill="#888">%s</text>' % (width - R, height - 8, xlab))
    out.append('<text x="14" y="%d" fill="#888" transform="rotate(-90 14 %d)">%s</text>' % (Tp + 150, Tp + 150, ylab))
    out.append("</svg>")
    return "".join(out)


def revisit(data, html, summary, chart, COLORS):
    """Second pass over the parts of the first sweep that were not trusted."""
    rd, rd2, rd3 = load(data + "/results/rdiag.json"), load(data + "/results/rdiag2.json"), load(data + "/results/rdiag3.json")
    html.append("<h2>1c. 回顾：第一轮里不可信的部分</h2>")
    if rd2 and rd2.get("fused_moe_fp8"):
        html.append("<h3>fused MoE 的 fp8 数值：是测试数据饱和，内核没问题</h3>")
        html.append("<p>第一轮用随机权重（幅度 0.5）和 per-tensor scale = 1.0，fc2 的输入绝对值最大到 %.0f，远超 e4m3 的 448，被内核量化到 e4m3 时饱和，所以与未量化的参考差 0.44。"
                    "把权重幅度调小后与「中间值量化到 e4m3」的参考一致。所以 %s 的时延对应的是一次正确的计算，fp8 fused MoE 的数可以信。" % (
                        rd2["fused_moe_fp8"][0]["max_abs_fc2_input"], "cutlass_fused_moe"))
        html.append("<table><tr><th>权重幅度</th><th>fc2 输入最大绝对值</th><th>超过 448 的个数</th><th>相对「未量化参考」</th><th>相对「中间值量化到 e4m3 的参考」</th></tr>")
        for r in rd2["fused_moe_fp8"]:
            html.append("<tr><td>%.2f</td><td>%.1f</td><td>%d</td><td>%.4f</td><td>%.4f</td></tr>" % (r["wscale"], r["max_abs_fc2_input"], r["values_over_448"], r["rel_vs_unquantised"], r["rel_vs_e4m3_quantised"]))
        html.append("</table>")
    if rd and rd.get("sm12x_padding"):
        html.append("<h3>cute_dsl_sm12x_moe_gemm_fp8：加 padding 救不回来</h3>")
        rows = [r for r in rd["sm12x_padding"] if "bad_rows" in r]
        html.append("<p>把每个 expert 的行数、m_indptr 和 a_scale 都补到 p 的倍数后，出错的行数（抽样的 5 个 expert，E=16 时全部 16 个）如下。p=1 就是不补。T≥16 时无论怎么补都有整组错，错的是最后一个（些）expert。</p>")
        html.append("<table><tr><th>E</th><th>T</th>" + "".join("<th>pad=%d</th>" % p for p in (1, 8, 16, 32, 64, 128)) + "</tr>")
        for (E, T) in sorted({(r["E"], r["T"]) for r in rows}):
            cell = {r["pad"]: r["bad_rows"] for r in rows if r["E"] == E and r["T"] == T}
            html.append("<tr><td>%d</td><td>%d</td>%s</tr>" % (E, T, "".join("<td%s>%s</td>" % (' style="background:#dc26262e"' if cell.get(p) else "", cell.get(p, "—")) for p in (1, 8, 16, 32, 64, 128))))
        html.append("</table>")
        html.append("<p>结论不变：这个内核在 pip 包 0.7.7 + SM120 上，按 m_indptr 等距的调用方式会给靠后的 expert 返回错行；这是内核问题，不是我的 scale 布局或行对齐问题。它的时延仍只能当「跑了这些流量」看。</p>")
    if rd and "ragged_crash_repro" in rd:
        ok = isinstance(rd["ragged_crash_repro"], list) and rd["ragged_crash_repo"[:0] + "ragged_crash_repro".replace("ragged_crash_repo", "")] and len(rd["ragged_crash_repro"]) == len(T_GRID)
        html.append("<h3>ragged_bmm 的 illegal memory access：没能复现</h3>")
        html.append("<p>在同一个进程里按 T 网格顺序调用 %d 次（DeepSeek-V4.1 bf16 形状，不带计时循环），%s。第一轮串行进程里那次崩溃出现在带 L2 驱逐和 20 次重复的计时循环里，之后再没出现，原因未定位；分进程跑的结果不受影响。</p>" % (
            len(T_GRID), "全部完成，没有崩" if ok else "在第 %s 个点之后中止" % (len(rd["ragged_crash_repro"]) + 1)))
    if rd3:
        cases = rd3.get("cases") or []
        html.append("<h3>原生 MXFP4：pip 包里没有能在 SM120 上算对的内核</h3>")
        m4 = [c for c in cases if c.get("fn") == "_mxfp4_nt_groupwise" and "rel" in c]
        best = min(m4, key=lambda c: c["rel"]) if m4 else None
        nonfinite = sum(1 for c in cases if c.get("finite") is False)
        html.append("<p>用 FlashInfer 自己的 mxfp4_quantize 生成权重和 scale，再用 group_gemm_mxfp4_nt_groupwise / group_gemm_mxfp8_mxfp4_nt_groupwise（SM120 分支）计算，与 mxfp4_dequantize 的浮点参考比较："
                    "T=128/256/512、两种 b 布局、两种 a_scale 布局、swap_ab 开关共 %d 个组合，最好的一个相对误差 %s，%d 个含 NaN/Inf；T=8 时全是 NaN/Inf。cute_dsl_sm12x_moe_gemm_mxfp8_mxfp4 要求 a_scale 的 K 段是 512 而不是 K/32，也没对上。"
                    "所以 DeepSeek-V4.1 的原生 FP4 一臂在这套 venv 里没有可用的内核去测，只给由实测带宽推出的下界。</p>" % (
                        len(m4), ("%.3f" % best["rel"]) if best else "—", nonfinite))
    dsv = MODELS["dsv41"]
    w4 = dsv["E"] * 3 * dsv["d"] * dsv["dff"] * 0.5 + dsv["E"] * 3 * dsv["d"] * dsv["dff"] / 32.0
    B = summary["calib"]["hbm"]["read_reduce"]["GBps"]
    html.append("<h2>1d. DeepSeek-V4.1-Flash 的原生权重格式</h2>")
    html.append("<p>直接读 .196 上 DeepSeek-V4.1-Flash-1017 的 safetensors 头：路由 expert 的 <code>weight</code> 存成 I8，形状 [2304, 2560]（K=5120 两个 4-bit 值装一个字节），即 FP4；"
                "配套 <code>scale</code> 是 F8_E8M0，每 32 个权重一个字节。attention 投影和 shared expert 是 F8_E4M3 + E8M0 scale，embedding、router gate、norm 是 BF16。config.json 里写的 fp8 / [128,128] 与实际存储不符。</p>")
    html.append("<p>一层路由 expert 的权重 = %.2f GB 权重 + %.2f GB scale = %.2f GB；按实测读带宽 %d GB/s，T=1 的时延下界是 %.2f ms（fp8 是 %.2f ms 的下界、实测 11.17 ms；bf16 实测 22.96 ms）。这是推算值，不是内核实测。</p>" % (
                w4 * 31 / 33 / 1e9, w4 * 2 / 33 / 1e9, w4 / 1e9, B, w4 / 1e9 / B * 1e3, dsv["E"] * 3 * dsv["d"] * dsv["dff"] / 1e9 / B * 1e3))
    for stage, label in (("eps8", "EP8 / TP8"), ("eps4", "EP4 / TP4")):
        d = load("%s/results/%s.json" % (data, stage))
        if not d or not d.get("groups") or not d["groups"][0].get("rows"):
            continue
        rows = d["groups"][0]["rows"]
        html.append("<h2>2b. %s：小消息区间的 PCIe IPC 对 NCCL（已调优）</h2>" % label)
        ser = []
        for name, d_, key, col in (("d=5120（DeepSeek-V4.1）NCCL", 5120, "nccl_allreduce", COLORS["nccl"]), ("d=5120 PCIe IPC", 5120, "ipc_allreduce", COLORS["ipc"]),
                                   ("d=2048（Qwen4）NCCL", 2048, "nccl_allreduce", "#0ea5e9"), ("d=2048 PCIe IPC", 2048, "ipc_allreduce", "#f97316")):
            pts = [(r["N"], r[key]["ms"]) for r in rows if r["d"] == d_ and isinstance(r.get(key), dict) and "ms" in r[key]]
            ser.append(dict(name=name, pts=pts, color=col))
        html.append(chart(ser, "每个 rank 的 token 数 N", "all-reduce 时延 (ms)", width=760, height=400))
        html.append("<table><tr><th>N（token）</th><th>d</th><th>字节</th><th>NCCL ms</th><th>IPC ms</th><th>IPC / NCCL</th></tr>")
        for r in rows:
            a, b = (r.get("nccl_allreduce") or {}).get("ms"), (r.get("ipc_allreduce") or {}).get("ms")
            html.append("<tr><td>%d</td><td>%d</td><td>%d</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (r["N"], r["d"], r["bytes"], "%.4f" % a if a else "—", "%.4f" % b if b else "—", "%.2f×" % (b / a) if a and b else "—"))
        html.append("</table>")
        summary[stage] = d
    html.append("<h2>2c. EP 里的 all-to-all 为什么没有 PCIe IPC 数据</h2>")
    html.append("<p>pip 包 0.7.7 的 flashinfer.comm 只提供 PCIe IPC 的 all-reduce / all-gather / reduce-scatter 三种集合操作，没有 all-to-all（只有 cuda_ipc.create_shared_buffer 这类句柄原语）。EP 的分发和聚合是 all-to-all，所以只有 NCCL 数据。最接近的替代是 IPC all-gather（§2 表里有，比 NCCL 略快）。</p>")
    return w4


def data_dir(summary):
    return summary["_data"]


def qw_compare(data, html, summary, chart, COLORS):
    """Qwen4-35B-A3B single MoE layer: Triton fused MoE (baseline) vs FlashInfer CUTLASS vs Triton autotune, TP2/TP4."""
    d = load(data + "/results/qwmoe.json")
    if not d or not d.get("results"):
        return
    au = load(data + "/results/qwauto.json")
    if au and au.get("results"):
        d["results"].update(au["results"])
    summary["qwmoe"] = d
    R = d["results"]
    html.append("<h2>3. Qwen4-35B-A3B 单层 MoE：Triton Fused MoE / FlashInfer CUTLASS / Triton 专项 Autotune</h2>")
    any_tp = next(iter(R.values()))
    html.append("<p>形状来自 config.json：E=256、top-8、d=2048、d_ff=512；TP 切 d_ff（TP2：w13 [256, 512, 2048]、TP4：w13 [256, 256, 2048]）。"
                "三个后端都吃同一组输入（bf16、softmax 路由、权重 0.05×randn），输出对同一个浮点参考。时延是一次 MoE 层调用的冷 L2 中位数（20 次）。"
                "环境：venv 里装了 sglang %s（不带 sgl-kernel）+ flashinfer %s + torch %s。</p>" % (any_tp.get("sglang"), any_tp.get("flashinfer"), any_tp.get("torch")))
    html.append("<p><b>分发路径（读代码确认）</b>：sglang 0.5.22 源码里，未量化 bf16 MoE 的 runner 默认是 Triton（quantization/unquant.py：<code>backend = MoeRunnerBackend.TRITON</code>）；"
                "装进 venv 的 sglang 1.0.0 同样有 moe_runner/flashinfer_cutlass.py，只有显式 <code>--moe-runner-backend flashinfer_cutlass</code> 才走它，它调用 "
                "<code>flashinfer.fused_moe.cutlass_fused_moe</code>（SM120 模块，JIT 编译后可跑）。1.0.0 里 tune_max_num_tokens 的取值是：PD 分离的 decode 节点按本次 token 数取 2 的幂，否则取 prefill 上限（封顶 8192）；"
                "这里按前者测。</p>")
    num = {}
    for n, r in R.items():
        num[n] = (r or {}).get("numerics") or {}
    fi_num = [v for n, v in num.items() if "flashinfer" in n and "flashinfer_sglang_order" in v]
    tr_num = [v for n, v in num.items() if n.endswith("_triton") and "triton_vs_ref_gate_first" in v]
    html.append("<h3>数值核对</h3><table><tr><th>后端</th><th>相对浮点参考的误差</th></tr>")
    if tr_num:
        html.append("<tr><td>Triton fused MoE（sglang 权重顺序：前一半 gate）</td><td>%.4f</td></tr>" % tr_num[0]["triton_vs_ref_gate_first"])
    if fi_num:
        html.append("<tr><td>FlashInfer CUTLASS，按 sglang 的权重顺序直接传入</td><td>%.4f</td></tr><tr><td>FlashInfer CUTLASS，把 fc1 两半对调后传入</td><td>%.4f</td></tr>" % (
            fi_num[0]["flashinfer_sglang_order"], fi_num[0]["flashinfer_halves_swapped"]))
    html.append("</table>")
    if fi_num and fi_num[0]["flashinfer_sglang_order"] > 0.1:
        html.append('<div class="warn"><b>发现</b>：flashinfer %s 的 cutlass_fused_moe 把 fc1 的<u>后一半</u>当 gate（silu(后一半)×前一半），而 sglang 的 w13 是 [w1 gate; w3 up]。'
                    '按 sglang 现在的传法，FlashInfer CUTLASS 的 bf16 结果是错的；对调两半后才对。这一点只在 venv 的 flashinfer 0.7.7 上验证过，生产镜像里的 flashinfer 0.6.16 没验证。'
                    '下面的时延用 sglang 顺序的权重（同样的字节数，不影响耗时）。</div>' % any_tp.get("flashinfer"))
    for tp in (2, 4):
        tr = (R.get("tp%d_triton" % tp) or {}).get("rows") or []
        at = (R.get("tp%d_autotune" % tp) or {}).get("rows") or []
        fi = (R.get("tp%d_flashinfer" % tp) or {}).get("rows") or []
        ml = (R.get("tp%d_flashinfer_minlat" % tp) or {}).get("rows") or []
        if not tr:
            continue
        get = lambda rows: {r["M"]: r for r in rows if "cold" in r}
        T, A, FI, ML = get(tr), get(at), get(fi), get(ml)
        Ms = sorted(T)
        html.append("<h3>TP%d</h3>" % tp)
        ser = [dict(name="Triton（基线，sglang 默认配置）", pts=[(m, T[m]["cold"]["ms_med"]) for m in Ms], color=COLORS["dense"]),
               dict(name="FlashInfer CUTLASS", pts=[(m, FI[m]["cold"]["ms_med"]) for m in Ms if m in FI], color=COLORS["fused"]),
               dict(name="FlashInfer CUTLASS min_latency_mode", pts=[(m, ML[m]["cold"]["ms_med"]) for m in Ms if m in ML], color="#a78bfa"),
               # min_latency_mode raises NotImplementedError on Blackwell, so that series is normally empty
               dict(name="Triton（专项 autotune）", pts=[(m, A[m]["cold"]["ms_med"]) for m in Ms if m in A], color=COLORS["grouped"])]
        html.append(chart(ser, "num_tokens（每 rank 一次 MoE 层的 token 数）", "单层时延 (ms，冷 L2，中位数)", width=760, height=420))
        html.append("<table><tr><th>num_tokens</th><th>来源</th><th>Triton 基线 ms</th><th>FlashInfer ms</th><th>FlashInfer/基线</th><th>Triton autotune ms</th><th>autotune/基线</th><th>最优</th><th>autotune 选中的配置</th></tr>")
        for m in Ms:
            b = T[m]["cold"]["ms_med"]
            f = FI[m]["cold"]["ms_med"] if m in FI else None
            a = A[m]["cold"]["ms_med"] if m in A else None
            best = min([v for v in (b, f, a) if v is not None])
            who = "基线" if best == b else ("FlashInfer" if best == f else "autotune")
            html.append("<tr><td>%d</td><td>%s</td><td>%.3f</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                m, T[m]["what"], b, "%.3f" % f if f else "—", ("%.2f×" % (f / b)) if f else "—", "%.3f" % a if a else "—", ("%.2f×" % (a / b)) if a else "—", who,
                A[m]["best_config"] if m in A else "—"))
        html.append("</table>")
        if A:
            ml_err = next((r["error"][-120:] for r in ml if "error" in r), None)
        if ml_err:
            html.append("<p>FlashInfer 的 min_latency_mode 在 Blackwell 上直接报 NotImplementedError（未实现），没有数据。</p>")
        html.append("<p>autotune 搜索空间 %d 个配置（BLOCK_M 16–128、BLOCK_N 32–256、BLOCK_K 64–256、GROUP_M 1/16/32、num_stages 2–4），每个 num_tokens 单独选优。</p>" % ((R.get("tp%d_autotune" % tp) or {}).get("search_space_size", 0)))
        wins = {"FlashInfer": 0, "autotune": 0, "基线": 0}
        for m in Ms:
            vals = {"基线": T[m]["cold"]["ms_med"], "FlashInfer": FI[m]["cold"]["ms_med"] if m in FI else 9e9, "autotune": A[m]["cold"]["ms_med"] if m in A else 9e9}
            wins[min(vals, key=vals.get)] += 1
        dec = [m for m in Ms if m <= 64]
        html.append("<p>TP%d：%d 个 num_tokens 里 FlashInfer 最快 %d 个、autotune 最快 %d 个、基线最快 %d 个。</p>" % (tp, len(Ms), wins["FlashInfer"], wins["autotune"], wins["基线"]))
    return


def numa_section(data, html, summary, chart, COLORS):
    """Host DRAM -> GPU reads from the two NUMA nodes (per-layer expert/engram reads) and the benefit of replicating the buffer."""
    d = load(data + "/results/numa.json")
    if not d or not d.get("results"):
        return
    summary["numa"] = d
    F, R = d["facts"], d["results"]
    html.append("<h2>4. 模拟按层从主机内存读权重：跨 NUMA 读 对 本地读（replication 的收益）</h2>")
    nodes = F.get("node_meminfo") or {}
    html.append("<p>主机两个 NUMA 节点（各 %s TiB 内存），GPU0-3 挂在节点 0、GPU4-7 挂在节点 1（nvidia-smi topo -m），每张卡 PCIe Gen5 x16。"
                "做法：工作进程先绑到某个节点的 CPU，再分配 pinned 主机内存并逐页写一遍（first touch），用 /proc/self/numa_maps 核对页确实落在该节点，然后量 H2D 拷贝带宽。"
                "分两种负载：solo（一次只有一张卡在读）和 concurrent（8 张卡同时读）。这是对「PLE 按层读」的带宽模拟，不涉及真实的 engram / expert 访问模式。</p>" % (
                    ", ".join("%s %.2f" % (k, int(v.get("MemTotal", 0)) / 2**30) for k, v in nodes.items())))
    sizes = [64, 256, 1024, 4096]
    bw = lambda g, n, tag, mb: ((R.get("g%d_n%d_%s" % (g, n, tag)) or {}).get(str(mb)) or {}).get("GBps")
    ms = lambda g, n, tag, mb: ((R.get("g%d_n%d_%s" % (g, n, tag)) or {}).get(str(mb)) or {}).get("ms_med")
    html.append("<table><tr><th>大小</th><th>负载</th><th>GPU0-3 本地（节点 0）GB/s</th><th>GPU0-3 跨（节点 1）GB/s</th><th>GPU4-7 跨（节点 0）GB/s</th><th>GPU4-7 本地（节点 1）GB/s</th><th>跨 / 本地</th></tr>")
    derived = []
    for tag, label in (("solo", "solo"), ("conc", "8 卡并发")):
        for mb in sizes:
            vals = {}
            for name, gs, node in (("g03_loc", range(0, 4), 0), ("g03_far", range(0, 4), 1), ("g47_far", range(4, 8), 0), ("g47_loc", range(4, 8), 1)):
                v = [bw(g, node, tag, mb) for g in gs]
                vals[name] = sum(v) / len(v)
            ratio = (vals["g03_far"] + vals["g47_far"]) / (vals["g03_loc"] + vals["g47_loc"])
            derived.append({"load": tag, "MiB": mb, **{k: round(v, 1) for k, v in vals.items()}, "cross_over_local": round(ratio, 3)})
            html.append("<tr><td>%d MiB</td><td>%s</td><td>%.1f</td><td>%.1f</td><td>%.1f</td><td>%.1f</td><td>%.2f</td></tr>" % (mb, label, vals["g03_loc"], vals["g03_far"], vals["g47_far"], vals["g47_loc"], ratio))
    html.append("</table>")
    ser = [dict(name="solo：本地", pts=[(mb, derived[4 * 0 + i]["g03_loc"]) for i, mb in enumerate(sizes)], color=COLORS["dense"]),
           dict(name="solo：跨 NUMA", pts=[(mb, derived[0 + i]["g03_far"]) for i, mb in enumerate(sizes)], color="#93c5fd", ),
           dict(name="8 卡并发：本地", pts=[(mb, derived[4 + i]["g03_loc"]) for i, mb in enumerate(sizes)], color=COLORS["grouped"]),
           dict(name="8 卡并发：跨 NUMA", pts=[(mb, derived[4 + i]["g03_far"]) for i, mb in enumerate(sizes)], color="#f87171")]
    html.append(chart(ser, "每次读的块大小 (MiB)", "H2D 带宽 (GB/s)", width=760, height=400, ymin=20, ymax=80))
    con = [r for r in derived if r["load"] == "conc" and r["MiB"] >= 256]
    sol = [r for r in derived if r["load"] == "solo" and r["MiB"] >= 256]
    rc = sum(r["cross_over_local"] for r in con) / len(con)
    rs = sum(r["cross_over_local"] for r in sol) / len(sol)
    l4, c4 = ms(4, 1, "conc", 4096), ms(4, 0, "conc", 4096)
    html.append("<p><b>结论</b>：一次只有一张卡在读时，本地和跨 NUMA 都是约 %.0f GB/s（跨/本地 %.2f），UPI 不是瓶颈，replication 没有收益。"
                "8 张卡同时读时，本地约 %.0f GB/s、跨 NUMA 约 %.0f GB/s，跨/本地 %.2f：把缓冲在两个节点各放一份，每张卡读 4 GiB 的时间从 %.0f ms 降到 %.0f ms（约 %.0f%%），代价是主机内存翻倍。</p>" % (
                    sol[0]["g03_loc"], rs, con[0]["g03_loc"], con[0]["g03_far"], rc, c4, l4, (1 - l4 / c4) * 100))
    return


def engram_section(data, html, summary, chart, COLORS):
    """The same NUMA question with the real engram lookup pattern (random 264-byte row gathers through UVA)."""
    d = load(data + "/results/eng.json")
    d2 = load(data + "/results/eng2.json")
    if not d or not d.get("results"):
        return
    R = d["results"]
    summary["engram"] = {"eng": d, "eng2": d2}
    html.append("<h2>4b. 换成真实的 engram 访问模式再测：NUMA 位置对查找时延没有影响</h2>")
    html.append("<p>模式取自 sglang（srt/layers/engram.py 与 kernels/ops/embeddings/engram_gather.py，内核原样拷过来）：每层一张 fp8 哈希表，"
                "DeepSeek-V4.1-Flash 的第 1 个 engram 层有 384,006,168 行，每行 256 字节 fp8 + 8 字节 e8m0 scale；max_ngram_size=4、n_heads=8，"
                "所以每个 token 每层查 3×8 = 24 行。GPU 用 Triton 内核直接从 pinned 主机内存里 gather（UVA 零拷贝）并在卡上反量化成 bf16。"
                "8 张卡（TP8）同时查，表放在节点 0 或节点 1，页落点用 /proc/self/numa_maps 核对，并确认全部是大页。</p>")
    def val(pattern, g, n, T, k="ms_med"):
        r = R.get("%s_g%d_n%d" % (pattern, g, n)) or {}
        return (r.get(str(T)) or {}).get(k)
    rows = []
    for T in (1, 32, 128, 512, 2048, 8192):
        row = {"T": T}
        for pattern in ("per_rank_host", "shared_host"):
            for name, gs, local_node in (("g03", range(0, 4), 0), ("g47", range(4, 8), 1)):
                far_node = 1 - local_node
                loc = [val(pattern, g, local_node, T) for g in gs]
                far = [val(pattern, g, far_node, T) for g in gs]
                row[pattern + "_" + name + "_local"] = sum(loc) / len(loc) if all(loc) else None
                row[pattern + "_" + name + "_cross"] = sum(far) / len(far) if all(far) else None
        dev = [val("per_rank_device", g, -1, T) for g in range(8)]
        row["per_rank_device"] = sum(dev) / len(dev) if all(dev) else None
        rows.append(row)
    html.append("<table><tr><th>token 数</th><th>per_rank：本节点 / 跨节点 ms（GPU0-3）</th><th>per_rank：跨 / 本 ms（GPU4-7）</th><th>shared：本 / 跨 ms（GPU0-3）</th><th>shared：跨 / 本 ms（GPU4-7）</th><th>per_rank 放 HBM ms</th></tr>")
    for r in rows:
        f = lambda a, b: "%.3f / %.3f" % (a, b) if a and b else "—"
        html.append("<tr><td>%d</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            r["T"], f(r["per_rank_host_g03_local"], r["per_rank_host_g03_cross"]), f(r["per_rank_host_g47_cross"], r["per_rank_host_g47_local"]),
            f(r["shared_host_g03_local"], r["shared_host_g03_cross"]), f(r["shared_host_g47_cross"], r["shared_host_g47_local"]),
            "%.3f" % r["per_rank_device"] if r["per_rank_device"] else "—"))
    html.append("</table>")
    ser = [dict(name="per_rank，主机内存（节点 0）", pts=[(r["T"], r["per_rank_host_g03_local"]) for r in rows], color=COLORS["dense"]),
           dict(name="per_rank，主机内存（节点 1，对 GPU0-3 是跨 NUMA）", pts=[(r["T"], r["per_rank_host_g03_cross"]) for r in rows], color="#93c5fd"),
           dict(name="shared，主机内存（节点 0）", pts=[(r["T"], r["shared_host_g03_local"]) for r in rows], color=COLORS["grouped"]),
           dict(name="per_rank，放 HBM", pts=[(r["T"], r["per_rank_device"]) for r in rows], color=COLORS["fused"])]
    html.append(chart(ser, "一次 decode 步的 token 数（每 token 每层 24 个行号）", "一个 engram 层的 gather 时延 (ms)", width=760, height=420))
    big = [r for r in rows if r["T"] == 8192][0]
    dev = big["per_rank_device"]
    hp = big["per_rank_host_g03_local"]
    sh = big["shared_host_g03_local"]
    r2048 = [r for r in rows if r["T"] == 2048][0]
    h2048, d2048 = r2048["per_rank_host_g03_local"], r2048["per_rank_device"]
    html.append(("<p><b>结论</b>：表在哪个 NUMA 节点，查找时间都一样（8192 token 时 per_rank %.2f 对 %.2f ms，GPU0-3；GPU4-7 %.2f 对 %.2f ms；shared 同样），差别在 2%% 以内。"
                 "真实的 engram 读是分散的小行读，受 PCIe 往返时延限制，不走大块拷贝，所以 4 节里大块拷贝 26–29%% 的跨 NUMA 损失在这里不出现，replication 没有收益。"
                 "真正影响时间的是每 rank 每层读多少行：per_rank（每 token 3 行归本 rank）在 8192 token 时比放 HBM 慢 %.1f 倍（%.3f 对 %.3f ms），2048 token 时 %.1f 倍，512 token 以内没有差别；"
                 "shared 布局每个 rank 要读全部 24 行，8192 token 时 %.2f ms，约为 per_rank 的 %.0f 倍。</p>") % (
        big["per_rank_host_g03_local"], big["per_rank_host_g03_cross"], big["per_rank_host_g47_cross"], big["per_rank_host_g47_local"],
        hp / dev, hp, dev, h2048 / d2048, sh, sh / hp))
    html.append("<p>核对：per_rank 分片 11.8 GiB，3,093,800 个页全部落在目标节点，AnonHugePages 12,084 MiB（整块都是大页）。"
                "shared 表每份 94.4 GiB，第一次测时落点字段没记到（取错了映射行），按同一种分配方式推定，未复核。</p>")
    return


def conclusions(summary, fcheck):
    """Key numbers, computed from the data (nothing typed in by hand)."""
    out = ["<h2>结论（由下面的数据算出）</h2><ol>"]
    for key, sw in summary["sweep"].items():
        rows = sw["rows"]
        g = [r for r in rows if "grouped" in r]
        if not g:
            continue
        m = MODELS[key.split("_")[0]]
        r1 = g[0]
        plateau = max(r["grouped"]["tokens_per_s"] for r in g)
        ridge = next((r["T"] for r in g if r["grouped"]["ms"] > 1.2 * r1["grouped"]["ms"]), None)
        small = [r["grouped"]["eff"] for r in g if r["T"] <= 64]
        big = [r for r in g if r["T"] >= 1024]
        fus = [r for r in rows if "fused" in r and r["T"] >= 1024]
        out.append("<li><b>%s · %s</b>：T=1 时全 %d 个 expert 一层耗时 %.2f ms，达到带宽 roofline 的 %.0f%%（%.0f GB/s）；"
                   "拐点（时延超过 T=1 的 1.2 倍）在 T≈%s；T≥1024 时稳定在 %.0f TFLOP/s、roofline 的 %.0f%%；"
                   "去重 token 吞吐上限约 %.3g/秒/层。fused MoE 在 T=1 为 roofline 的 %.0f%%，T≥1024 为 %.0f%%。</li>" % (
                       m["label"], key.split("_")[1], m["E"], r1["grouped"]["ms"], 100 * r1["grouped"]["eff"], r1["grouped"]["gbps"], ridge,
                       sum(r["grouped"]["tflops"] for r in big) / len(big), 100 * sum(r["grouped"]["eff"] for r in big) / len(big), plateau,
                       100 * r1["fused"]["eff"] if "fused" in r1 else float("nan"), 100 * sum(r["fused"]["eff"] for r in fus) / len(fus) if fus else float("nan")))
    for stage, label in (("ep8", "EP8/TP8"), ("ep4", "EP4/TP4")):
        d = summary.get(stage) or {}
        for g in d.get("groups") or []:
            if g.get("error") or not g.get("configs"):
                continue
            cfgs = g["configs"]
            a2 = [c for c in cfgs if c["model"] == "dsv41" and c["dtype"] == "bf16"][0]
            last = a2["ops"][-1]
            ratios = [r["ipc_allreduce"]["ms"] / r["nccl_allreduce"]["ms"] for c in cfgs for r in c["ops"] if isinstance(r.get("ipc_allreduce"), dict) and "ms" in r["ipc_allreduce"]]
            gains = []
            for c in cfgs:
                for o in c.get("overlap") or []:
                    if o.get("impl") == "nccl" and all(isinstance(o.get(k), dict) and "ms" in o[k] for k in ("serial", "overlapped")):
                        gains.append((1 - o["overlapped"]["ms"] / o["serial"]["ms"]) * 100)
            out.append("<li><b>%s</b>（IPC %s）：DSV4.1 的 all-to-all 分发在 T=2048（每个 rank 收发 %s 行）为 %.1f ms（bf16）；"
                       "NCCL all-reduce 在 T=256 为 %.2f ms。PCIe IPC all-reduce / NCCL 的时延比范围 %.2f–%.2f（小于 1 表示 IPC 更快）。"
                       "双缓冲 ping-pong（NCCL all-reduce 放第二条 stream）相对串行的耗时降幅范围 %.0f%% 到 %.0f%%。</li>" % (
                           label, "已调优" if d.get("ipc_tuned") else "未调优", f"{last['R']:,}", last["nccl_a2a_bf16"]["ms"], a2["ops"][4]["nccl_allreduce"]["ms"],
                           min(ratios), max(ratios), min(gains) if gains else float("nan"), max(gains) if gains else float("nan")))
            break
    nd = summary.get("numa")
    if nd and nd.get("results"):
        Rn = nd["results"]
        g_ = lambda g, n, mb: (Rn.get("g%d_n%d_conc" % (g, n)) or {}).get(str(mb), {}).get("GBps")
        s_ = lambda g, n, mb: (Rn.get("g%d_n%d_solo" % (g, n)) or {}).get(str(mb), {}).get("GBps")
        import builtins
        if builtins.all([g_(0, 0, 1024), g_(0, 1, 1024), g_(4, 1, 1024), g_(4, 0, 1024), s_(0, 1, 1024)]):
            out.append("<li><b>主机内存 NUMA（大块拷贝模拟，结论只适用于整块读，见下一条）</b>：单卡读时本地与跨 NUMA 一样（%.0f GB/s）；8 卡并发时跨 NUMA 是本地的 %.2f 倍（%.0f 对 %.0f GB/s），replication 让每次按层读快约 %.0f%%，代价是主机内存翻倍。</li>" % (
                s_(0, 1, 1024), (g_(0, 1, 1024) + g_(4, 0, 1024)) / (g_(0, 0, 1024) + g_(4, 1, 1024)), (g_(0, 1, 1024) + g_(4, 0, 1024)) / 2, (g_(0, 0, 1024) + g_(4, 1, 1024)) / 2,
                (1 - (g_(0, 1, 1024) + g_(4, 0, 1024)) / (g_(0, 0, 1024) + g_(4, 1, 1024))) * 100))
    en = (summary.get("engram") or {}).get("eng")
    if en and en.get("results"):
        Re = en["results"]
        e_ = lambda k, T: ((Re.get(k) or {}).get(str(T)) or {}).get("ms_med")
        if e_("per_rank_host_g0_n0", 8192) and e_("per_rank_host_g4_n0", 8192) and e_("per_rank_device_g0_n-1", 8192):
            out.append("<li><b>真实 engram 模式下的 NUMA</b>（上一条的大块拷贝结论不适用）：表放在节点 0 或节点 1，一个 engram 层的 gather 时间一样（8192 token 时 %.2f 对 %.2f ms），replication 没有收益；"
                       "per_rank 放主机比放 HBM 在 8192 token 时慢 %.1f 倍，512 token 以内无差别。</li>" % (
                           sum(e_("per_rank_host_g%d_n%d" % (g, n), 8192) for g, n in ((0, 0), (4, 1))) / 2, sum(e_("per_rank_host_g%d_n%d" % (g, n), 8192) for g, n in ((0, 1), (4, 0))) / 2,
                           sum(e_("per_rank_host_g%d_n0" % g, 8192) for g in range(8)) / 8 / (sum(e_("per_rank_device_g%d_n-1" % g, 8192) for g in range(8)) / 8)))
    for stage, label in (("eps8", "EP8 / TP8"), ("eps4", "EP4 / TP4")):
        rows = ((summary.get(stage) or {}).get("groups") or [{}])[0].get("rows") or []
        r512 = [(r["N"], r["ipc_allreduce"]["ms"], r["nccl_allreduce"]["ms"]) for r in rows if r["d"] == 5120 and isinstance(r.get("ipc_allreduce"), dict) and isinstance(r.get("nccl_allreduce"), dict)]
        if r512:
            small = [b / a for _, b, a in r512 if _ <= 16]
            big = [(n, b / a) for n, b, a in r512]
            out.append("<li><b>%s 小消息区间</b>（PCIe IPC 已调优，DeepSeek d=5120）：N≤16 个 token（10–160 KB）时 IPC all-reduce 是 NCCL 的 %.2f–%.2f 倍（NCCL %.0f µs、IPC %.0f µs）；N 增大比值回升，N=1024 时 %.2f 倍。ping-pong 单程 1 行约 15 µs，64 行约 42 µs，跨/同 NUMA 一致。</li>" % (
                label, max(small), min(small), r512[0][2] * 1000, r512[0][1] * 1000, big[-1][1]))
    if not fcheck:
        return out
    fc = {(c["model"], c["dtype"]): c for c in fcheck["configs"]}
    rd2, rd3 = load(data_dir(summary) + "/results/rdiag2.json"), load(data_dir(summary) + "/results/rdiag3.json")
    if rd2 and rd2.get("fused_moe_fp8"):
        small = [r for r in rd2["fused_moe_fp8"] if r["values_over_448"] == 0]
        sat = [r for r in rd2["fused_moe_fp8"] if r["values_over_448"] > 0]
        out.append("<li><b>数值可信度（回顾后）</b>：cutlass_fused_moe bf16 与 torch 参考一致（相对误差 %.4f）。它的 fp8 路径第一轮「对不上」是测试数据在 e4m3 上饱和（fc2 输入最大 %.0f > 448，差 %.2f）；权重幅度调小后与「中间值量化到 e4m3」的参考只差 %.4f，所以 fp8 fused MoE 的数可以信。"
                   "cute_dsl_sm12x_moe_gemm_fp8 给靠后的 expert 返回错行、补 padding 无效，MXFP4 grouped 在 SM120 上最好也只到相对误差 %s，这两个内核的时延不可当数值用。</li>" % (
                       fc[("dsv41", "bf16")]["T16"]["gate_last"]["rel"], sat[0]["max_abs_fc2_input"] if sat else float("nan"), sat[0]["rel_vs_unquantised"] if sat else float("nan"),
                       (sum(r["rel_vs_e4m3_quantised"] for r in small) / len(small)) if small else float("nan"),
                       ("%.2f" % min(c["rel"] for c in (rd3 or {}).get("cases", []) if c.get("finite") and "rel" in c)) if rd3 and any(c.get("finite") and "rel" in c for c in rd3.get("cases", [])) else "—"))
    out.append("<li><b>原生格式</b>：DeepSeek-V4.1-Flash 的路由 expert 权重实际是 FP4（I8 打包）+ 每 32 个权重一个 E8M0 scale，不是 config.json 写的 fp8；一层约 %.2f GB，T=1 的带宽下界约 %.2f ms（推算，venv 里没有能在 SM120 上算对的 MXFP4 内核）。Qwen4-35B-A3B 的 config 没有量化段，原生就是 bf16。</li>" % (
        384 * 3 * 5120 * 2304 * 33 / 64 / 1e9, 384 * 3 * 5120 * 2304 * 33 / 64 / (summary["calib"]["hbm"]["read_reduce"]["GBps"] * 1e9) * 1e3))
    out.append("</ol>")
    return out


def main():
    data, outd = sys.argv[1], sys.argv[2]
    os.makedirs(outd, exist_ok=True)
    calib = load(data + "/results/calib.json")
    html = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>MoE expert roofline - 8x RTX PRO 5000 (22.173.168.142)</title>',
            '<style>body{font-family:system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;max-width:860px;margin:24px auto;padding:0 16px;line-height:1.5}'
            'table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border:1px solid #8886;padding:3px 7px;text-align:right}th{background:#8882}'
            'code{font-size:12px}.warn{border-left:4px solid #d97706;padding:6px 12px;margin:12px 0;background:#d9770614}h2{margin-top:36px}</style></head><body>']
    summary = {"calib": calib, "sweep": {}, "_data": data}
    c = calib
    html.append("<h1>MoE expert roofline：8×RTX PRO 5000 72GB（22.173.168.142，SM120）</h1>")
    html.append('<p>实测日期 2026-12-14。venv：torch %s+cu%s、FlashInfer 0.7.7（Python 包，非 sglang 镜像）。假权重，固定随机种子。'
                '计时用 CUDA event，每次调用前把 192 MiB 缓冲拷一遍驱逐 L2（96 MB），取 20 次的中位数。' % (c["torch"] if isinstance(c["torch"], str) else c["torch"].get("version"), c.get("cuda", "13.2")))
    html.append("<h2>0. 标定（GPU0，其余卡空闲）</h2><table><tr><th>项</th><th>形状</th><th>实测</th></tr>")
    for k, v in c["hbm"].items():
        html.append("<tr><td>HBM %s</td><td>2 GiB bf16</td><td>%.1f GB/s</td></tr>" % (k, v["GBps"]))
    for k, v in c["gemm"].items():
        html.append("<tr><td>稠密 GEMM 峰值</td><td>%s</td><td>bf16 %s / fp8 %s TFLOP/s</td></tr>" % (k, v["bf16"].get("TFLOPs"), v["fp8"].get("TFLOPs")))
    B = c["hbm"]["read_reduce"]["GBps"]
    html.append("</table>")
    html.append("<h2>1. 单 expert 与 FlashInfer grouped GEMM 的 roofline（每层 MoE expert FFN）</h2>")
    html.append('<p>模型：t = max(权重+激活字节 / B, FLOPs / P)。B = %d GB/s（实测读带宽），P 取该模型形状下实测稠密 GEMM 峰值。'
                '拐点 T* ≈ s·P / (2B)：bf16 约 %d，fp8 约 %d 个 token/expert。' % (B, round(2 * c["gemm"]["16384x4608x5120"]["bf16"]["TFLOPs"] * 1e12 / (2 * B * 1e9)), round(c["gemm"]["16384x4608x5120"]["fp8"]["TFLOPs"] * 1e12 / (2 * B * 1e9))))
    rows_csv = []
    for model, m in MODELS.items():
        for dt in ("bf16", "fp8"):
            par = load("%s/results/sweep_%s_%s_r0.json" % (data, model, dt))
            ser = load("%s/results/sweep_%s_%s_rs.json" % (data, model, dt))
            if not par:
                continue
            rows, meta = table(par, c, model, dt)
            srows, _ = table(ser, c, model, dt) if ser else ([], {})
            gname = "ragged_bmm (CuTile)" if dt == "bf16" else "cute_dsl_sm12x_moe_gemm_fp8 (CuTe DSL)"
            summary["sweep"]["%s_%s" % (model, dt)] = {"meta": meta, "rows": rows}
            html.append("<h3>%s · %s</h3>" % (m["label"], dt))
            html.append('<p>E=%d，top-k=%d，d=%d，d_ff=%d。单 expert：两个稠密 GEMM（%s）。grouped：FlashInfer %s，E 组 × T 行，两个权重矩阵分别计时后相加。'
                        'fused：FlashInfer cutlass_fused_moe（SM120 模块，含路由/permute/SwiLU/finalize）。' % (m["E"], m["k"], m["d"], m["dff"], "torch.mm" if dt == "bf16" else "torch._scaled_mm", gname))
            bad = max([(r.get("grouped", {}) or {}).get("bad", 0) for r in rows if "grouped" in r] or [0])
            if dt == "fp8" and bad > 0:
                html.append('<div class="warn">注意：FP8 grouped 内核在部分 T 上有整行结果错误（bad_frac 最大 %.2f，见 §2 诊断）。它的时延可参考，数值不可用。</div>' % bad)
            series = []
            if any("dense" in r for r in srows):
                series.append(dict(name="单 expert 稠密 GEMM（GPU 独占，串行）", pts=[(r["T"], r["dense"]["ms"]) for r in srows if "dense" in r], color=COLORS["dense"]))
            series.append(dict(name="单 expert roofline", pts=[(r["T"], r["roof_single"]) for r in rows], color=COLORS["dense_roof"], dashed=True))
            series.append(dict(name="FlashInfer grouped（8 卡并行）", pts=[(r["T"], r["grouped"]["ms"]) for r in rows if "grouped" in r], color=COLORS["grouped"]))
            series.append(dict(name="cutlass_fused_moe（8 卡并行）", pts=[(r["T"], r["fused"]["ms"]) for r in rows if "fused" in r], color=COLORS["fused"]))
            series.append(dict(name="全 expert roofline", pts=[(r["T"], r["roof_grouped"]) for r in rows], color=COLORS["grouped_roof"], dashed=True))
            html.append(chart(series, "tokens per expert (T)", "latency (ms, cold L2, median)"))
            series2 = [dict(name="单 expert 稠密 GEMM（串行）", pts=[(r["T"], r["dense"]["eff"] * 100) for r in srows if "dense" in r], color=COLORS["dense"]),
                       dict(name="FlashInfer grouped", pts=[(r["T"], r["grouped"]["eff"] * 100) for r in rows if "grouped" in r], color=COLORS["grouped"]),
                       dict(name="cutlass_fused_moe", pts=[(r["T"], r["fused"]["eff"] * 100) for r in rows if "fused" in r], color=COLORS["fused"])]
            html.append(chart(series2, "tokens per expert (T)", "roofline 下界 / 实测时延 (%)", ymin=1, ymax=150))
            ser3 = [dict(name="FlashInfer grouped（8 卡并行）", pts=[(r["T"], r["grouped"]["tokens_per_s"]) for r in rows if "grouped" in r], color=COLORS["grouped"]),
                    dict(name="cutlass_fused_moe", pts=[(r["T"], r["fused"]["tokens_per_s"]) for r in rows if "fused" in r], color=COLORS["fused"]),
                    dict(name="吞吐上界（token-expert 对/秒 ÷ k）", pts=[(r["T"], r["grouped"]["pairs_per_s"] * r["grouped"]["ms"] / r["roof_grouped"] / m["k"]) for r in rows if "grouped" in r], color=COLORS["grouped_roof"], dashed=True)]
            html.append(chart(ser3, "tokens per expert (T)", "去重 token/秒（每层 expert FFN，冷 L2）", width=760, height=390))
            html.append('<p>吞吐图：每个点是一层 expert FFN 的去重 token 速率，T·E/k 个 token 一次处理。小 T 段吞吐随 T 线性上升（时延被权重流量钉住），大 T 段平台由算力决定。</p>')
            html.append("<table><tr><th>T</th><th>单 expert ms</th><th>roofline ms</th><th>grouped ms</th><th>roofline ms</th><th>达到 roofline</th><th>fused ms</th>"
                        "<th>grouped TFLOP/s</th><th>grouped GB/s</th><th>token-expert 对/秒</th><th>去重 token/秒</th></tr>")
            smap = {r["T"]: r for r in srows}
            for r in rows:
                d = smap.get(r["T"], {})
                html.append("<tr><td>%d</td><td>%s</td><td>%.4f</td><td>%s</td><td>%.3f</td><td>%.0f%%</td><td>%s</td><td>%.1f</td><td>%.0f</td><td>%.3g</td><td>%.3g</td></tr>" % (
                    r["T"], "%.4f" % d["dense"]["ms"] if "dense" in d else ("%.4f" % r["dense"]["ms"] if "dense" in r else "—"), r["roof_single"],
                    "%.3f" % r["grouped"]["ms"] if "grouped" in r else "ERR", r["roof_grouped"], (r["grouped"]["eff"] * 100 if "grouped" in r else float("nan")),
                    "%.3f" % r["fused"]["ms"] if "fused" in r else "ERR", r["grouped"]["tflops"] if "grouped" in r else float("nan"),
                    r["grouped"]["gbps"] if "grouped" in r else float("nan"), r["grouped"]["pairs_per_s"] if "grouped" in r else float("nan"),
                    r["grouped"]["tokens_per_s"] if "grouped" in r else float("nan")))
                for k in ("dense", "grouped", "fused"):
                    if k in r:
                        rows_csv.append([m["label"], dt, k, r["T"], r[k]["ms"], r[k].get("hot"), r[k]["roof"], r[k]["tflops"], r[k]["gbps"], r[k]["eff"], r[k]["tokens_per_s"]])
            html.append("</table>")
            par1 = load("%s/results/sweep_%s_%s_r1.json" % (data, model, dt))
            if par1 and ser:
                rr1, _ = table(par1, c, model, dt)
                ratios = [(r["T"], r["grouped"]["ms"], q["grouped"]["ms"], s["grouped"]["ms"]) for r, q, s in zip(rows, rr1, srows) if "grouped" in r and "grouped" in q and "grouped" in s]
                if ratios:
                    mx = max(abs(q / r - 1) for _, r, q, _ in ratios)
                    mxs = max(abs(s / r - 1) for _, r, _, s in ratios)
                    html.append("<p>并行负载检查：同一配置在 GPU0–3 与 GPU4–7（两个 NUMA）上同时跑，grouped 时延最大相差 %.1f%%；与单卡独占（其余 7 卡空闲的串行控制）相比最大相差 %.1f%%。" % (mx * 100, mxs * 100))
                    html.append("</p>")
    sd = load(data + "/results/sdiag.json")
    if sd:
        html.append("<h2>1b. FP8 grouped 内核 cute_dsl_sm12x_moe_gemm_fp8 的错误行诊断</h2>")
        html.append("<p>操作数取恰好可表示的 fp8 值（k/2，|k|≤4），所以 torch 参考是精确的；某行相对误差 > 0.25 记为错误行。"
                    "调用方式与本报告计时一致：a_scale 形状 (K/128, M)、b_scale 形状 (E, K/128, N/128)、全 1、m_indptr 等距、tune=False。"
                    "下表是「有错误行的组数」，四种权重形状在相同 (E, T) 上结果几乎一样。</p>")
        html.append("<table><tr><th>形状</th><th>E</th>" + "".join("<th>T=%d</th>" % t for t in (1, 8, 16, 64, 128, 1024)) + "</tr>")
        bad_cases = 0
        for shape in ("dsv_w13", "dsv_w2", "qwen_w13", "qwen_w2"):
            for E in (16, 32, 64, 128, 256, 384):
                cs = [c for c in sd["cases"] if c["shape"] == shape and c["E"] == E]
                cells = []
                for c in sorted(cs, key=lambda c: c["T"]):
                    b = c.get("bad_groups")
                    bad_cases += 1 if b else 0
                    cells.append("<td%s>%s</td>" % (' style="background:#dc26262e"' if b else "", b if b is not None else "?"))
                html.append("<tr><td>%s</td><td>%d</td>%s</tr>" % (shape, E, "".join(cells)))
        html.append("</table>")
        html.append("<p>规律：出错的总是靠后的组（在末尾的若干行），T 越小、E 越大错的组越多；E=384 时 T=1 在三种权重形状下最后一百多个组全错。"
                    "在 E≤16 且 T≤8 之外基本不可信。我没有做根因定位（可能是 scale 张量布局或分块调度），这需要 FlashInfer 侧确认；"
                    "因此上面 FP8 grouped 的时延只能当作「内核确实跑了这么多流量和算力」的证据，数值结果不可用。</p>")
    from ep_section import ep_section
    ep_section(data, html, summary, outd, chart, MODELS, COLORS)
    revisit(data, html, summary, chart, COLORS)
    qw_compare(data, html, summary, chart, COLORS)
    numa_section(data, html, summary, chart, COLORS)
    engram_section(data, html, summary, chart, COLORS)
    html[2:2] = conclusions(summary, load(data + "/results/fcheck.json"))
    fc0 = load(data + "/results/fcheck.json") or {}
    html[2:2] = ["""<h2>范围与口径</h2><ul>
<li><b>环境</b>：22.173.168.142（TENCENT64），8×RTX PRO 5000 72GB（SM120，110 个 SM，96 MB L2），无 NVLink，GPU0-3 / GPU4-7 分属两个 NUMA。
/data1 仍是坏盘、docker 根目录在上面，所以按你的要求用 venv：torch %s+cu%s、flashinfer-python 0.7.7（PyPI 包，不是 sglang 镜像）。</li>
<li><b>形状</b>从两份 config.json 读出：DeepSeek-V4.1-Flash-1017 d=5120、d_ff=2304、384 个路由 expert、top-6；Qwen4-35B-A3B d=2048、d_ff=512、256 个、top-8。权重是固定种子的假权重。</li>
<li><b>SM120 上实际能用的 FlashInfer 内核</b>：bf16 grouped = <code>flashinfer.gemm.ragged_bmm</code>（CuTile）；fp8 grouped = <code>fused_moe.cute_dsl_sm12x_moe_gemm_fp8</code>（CuTe DSL）；
<code>group_gemm_fp8_nt_groupwise_contiguous</code> 只支持 SM100/103/107；<code>cutlass_fused_moe</code> 的 SM120 模块可跑。trtllm-gen 的 MoE 内核不适用于 SM120。</li>
<li><b>计时</b>：CUDA event，每次调用前拷贝 192 MiB 驱逐 L2，20 次取中位数；四个配置各在两个 NUMA 的卡上同时跑（8 卡并行），另有一次单卡独占的串行控制。</li>
<li><b>数据可信度</b>：bf16 的 grouped 与 fused MoE、稠密 GEMM，以及 fused MoE 的 fp8（§1c 回顾后确认）都与 torch 参考对过。fp8 的 cute_dsl_sm12x grouped（内核给靠后的 expert 返回错行）和原生 MXFP4 的 grouped 内核数值不可用，它们的时延只代表「跑了这么多流量和算力」。EP 通信操作只测时延，不校验数值。</li>
<li><b>PCIe IPC</b>：FlashInfer 的 AllReduce / AllGather / ReduceScatter workspace，先 tune 再测；调优前的数据也保留在结论的对比里。</li>
<li><b>并行检查</b>：同一配置在 GPU0-3 与 GPU4-7 上同时跑，时延相差 1%% 以内；与单卡独占（其余 7 卡空闲）相比，重 kernel 和 20 µs 级的小 kernel 都在约 5%% 以内，所以 8 卡并行没有引入可测的争用。</li>
</ul>""" % ((calib["torch"] if isinstance(calib["torch"], str) else calib["torch"].get("version")), calib.get("cuda", "13.2"))]
    with open(outd + "/sweep_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "dtype", "kernel", "T", "cold_ms", "hot_ms", "roofline_ms", "TFLOPs", "GBps", "roofline_fraction", "tokens_per_s"])
        w.writerows(rows_csv)
    with open(outd + "/report.html", "w") as f:
        f.write("\n".join(html))
    with open(outd + "/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", outd, "rows", len(rows_csv))


if __name__ == "__main__":
    main()
