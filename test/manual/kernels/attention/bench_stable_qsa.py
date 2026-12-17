"""Compare stable QSA against the masked PyTorch argsort baseline on CUDA."""

import argparse
from functools import partial
from statistics import median

import torch

from sglang.kernels.ops.attention.fast_topk import stable_qsa


def reference(logits, row_starts, row_ends, topk, *, index_order=False):
    """Original masked argsort on finite valid scores, plus optional ID order.

    The historical baseline relies on valid scores being greater than -inf.
    Separate correctness tests use row slices, including valid -inf and NaN.
    """
    rows, width = logits.shape
    starts = row_starts.to(torch.long).reshape(-1, 1)
    ends = row_ends.to(torch.long).reshape(-1, 1)
    columns = torch.arange(width, device=logits.device)
    valid = (columns >= starts) & (columns < ends)
    ordered = torch.argsort(
        logits.masked_fill(~valid, float("-inf")), dim=1, descending=True, stable=True
    )[:, :topk]
    n = ordered.shape[1]
    result = torch.full((rows, topk), -1, dtype=torch.int32, device=logits.device)
    keep = torch.arange(n, device=logits.device) < ends - starts
    result[:, :n] = (ordered - starts).masked_fill(~keep, -1).to(torch.int32)
    if index_order:
        sign = torch.iinfo(result.dtype).min
        result = (result ^ sign).sort(dim=-1).values ^ sign
    return result


def elapsed_us(fn, args, repeat):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    opts = parser.parse_args()
    torch.manual_seed(42)
    for rows, width in [
        (1, 1185),
        (1, 2048),
        (4, 2048),
        (32, 2048),
        (1, 4096),
        (4741, 1185),
        (4741, 2048),
    ]:
        x = torch.randint(-64, 65, (rows, width), device="cuda").float()
        starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
        ends = (
            torch.arange(1, rows + 1, device="cuda", dtype=torch.int32) // 4
            if rows > 1000
            else torch.full_like(starts, min(width, 1185))
        )
        args = x, starts, ends, 512
        for index_order in (False, True):
            baseline = partial(reference, index_order=index_order)
            candidate = partial(stable_qsa, index_order=index_order)
            expected = baseline(*args)
            for fn in (baseline, candidate):
                for _ in range(5):
                    actual = fn(*args)
                assert torch.equal(actual, expected)
            samples = {baseline: [], candidate: []}
            for _ in range(opts.rounds):
                for fn in (baseline, candidate, candidate, baseline):
                    samples[fn].append(elapsed_us(fn, args, 10 if rows > 1000 else 100))
            a, b = [median(samples[fn]) for fn in (baseline, candidate)]
            print(
                f"{rows=} {width=} {index_order=} reference_us={a:.3f} stable_us={b:.3f} speedup={a/b:.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
