import pytest
import torch

import mini_cuda_ops
from mini_cuda_ops.triton_ops import triton_smoke_add


@pytest.mark.parametrize("n", [0, 1, 3, 4, 1023, 1024, 1_048_579])
def test_cuda_smoke_add(n: int) -> None:
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out = mini_cuda_ops.smoke_add(a, b)
    ref = a + b
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


@pytest.mark.parametrize("n", [0, 1, 3, 4, 1023, 1024, 1_048_579])
def test_triton_smoke_add(n: int) -> None:
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    out = triton_smoke_add(a, b)
    ref = a + b
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


def test_cuda_graph_capture_and_replay() -> None:
    n = 1_048_579
    g_a = torch.randn(n, device="cuda", dtype=torch.float32)
    g_b = torch.randn(n, device="cuda", dtype=torch.float32)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = mini_cuda_ops.smoke_add(g_a, g_b)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = mini_cuda_ops.smoke_add(g_a, g_b)

    for _ in range(3):
        na = torch.randn(n, device="cuda", dtype=torch.float32)
        nb = torch.randn(n, device="cuda", dtype=torch.float32)
        g_a.copy_(na)
        g_b.copy_(nb)
        graph.replay()
        assert torch.equal(g_out, na + nb)
