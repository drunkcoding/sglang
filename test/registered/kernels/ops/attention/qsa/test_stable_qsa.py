"""Stable QSA selection, including the smaller-index tie break at the cutoff."""

import pytest
import torch

from sglang.kernels.ops.attention.fast_topk import stable_qsa
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="nightly", runner_config="1-gpu-large")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "width,k",
    [
        (0, 8),
        (13, 512),
        (1024, 512),
        (1185, 512),
        (2048, 512),
        (4096, 2048),
        (4101, 512),
    ],
)
@pytest.mark.parametrize("index_order", [False, True])
def test_ragged_selection(device, width, k, index_order):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(123)
    scores = torch.randint(-4, 5, (7, width + 9)).float()[:, :width]
    starts = torch.tensor([0, 0, 1, 3, 0, 5, 0], dtype=torch.int32).clamp_max(width)
    lengths = torch.tensor([0, 1, k - 1, k, k + 1, width, width], dtype=torch.int32)
    ends = (starts + lengths).clamp_max(width)
    if width >= 8:
        scores[-1, :8] = torch.tensor(
            [0.0, -0.0, torch.inf, -torch.inf, torch.nan, torch.nan, 0.0, -0.0]
        )
        scores[4].fill_(1)
        scores[5].fill_(-torch.inf)
    expected = torch.full((7, k), -1, dtype=torch.int32)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        order = scores[row, start:end].argsort(descending=True, stable=True)[:k]
        if index_order:
            order = order.sort().values
        expected[row, : len(order)] = order
    x = torch.empty_strided(scores.shape, scores.stride(), device=device).copy_(scores)
    args = x, starts.to(device), ends.to(device), k
    actual = stable_qsa(*args, index_order=index_order)
    assert actual.dtype == torch.int32
    assert torch.equal(actual.cpu(), expected)
    if device == "cuda" and width:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = stable_qsa(*args, index_order=index_order)
        graph.replay()
        assert torch.equal(replayed.cpu(), expected)


def test_invalid_metadata_and_empty_batch():
    x = torch.empty(0, 16)
    bounds = torch.empty(0, dtype=torch.long)
    assert stable_qsa(x, bounds, bounds, 8).shape == (0, 8)
    with pytest.raises(ValueError):
        stable_qsa(x, bounds, bounds, 0)
    with pytest.raises(ValueError):
        stable_qsa(x, bounds.float(), bounds, 8)
