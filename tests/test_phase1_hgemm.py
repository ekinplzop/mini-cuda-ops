import pytest
import torch

import mini_cuda_ops


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (out.float() - ref.float()).norm().item()
    denom = ref.float().norm().item()
    return diff / denom if denom > 0 else diff


@pytest.mark.parametrize("version", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("m,n,k", [(128, 128, 128), (512, 512, 512), (130, 256, 128), (256, 3584, 3584)])
def test_hgemm_fp16_parity(version: int, m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    scale = 0.5 / ((k / 16.0) ** 0.5)
    a = (torch.rand(m, k, device="cuda", dtype=torch.float16) * 2 - 1) * scale
    b = (torch.rand(k, n, device="cuda", dtype=torch.float16) * 2 - 1) * scale
    out = mini_cuda_ops.hgemm(a, b, version=version)
    ref = torch.matmul(a.float(), b.float()).half()
    assert _rel_l2(out, ref) < 1e-3, f"v{version} ({m},{n},{k}) rel_l2={_rel_l2(out, ref):.3e}"
    assert (out.float() - ref.float()).abs().max().item() < 1e-2


@pytest.mark.parametrize("m,n,k", [(256, 256, 256), (1024, 3584, 3584)])
def test_hgemm_bf16_v5_parity(m: int, n: int, k: int) -> None:
    torch.manual_seed(1)
    scale = 0.5 / ((k / 16.0) ** 0.5)
    a = (torch.rand(m, k, device="cuda", dtype=torch.bfloat16) * 2 - 1) * scale
    b = (torch.rand(k, n, device="cuda", dtype=torch.bfloat16) * 2 - 1) * scale
    out = mini_cuda_ops.hgemm(a, b, version=5)
    ref = torch.matmul(a.float(), b.float()).bfloat16()
    assert _rel_l2(out, ref) < 1e-2
    assert (out.float() - ref.float()).abs().max().item() < 5e-2


def test_hgemm_v5_cudagraph() -> None:
    m, n, k = 256, 1024, 1024
    g_a = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.05
    g_b = torch.randn(k, n, device="cuda", dtype=torch.float16) * 0.05
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = mini_cuda_ops.hgemm(g_a, g_b, version=5)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = mini_cuda_ops.hgemm(g_a, g_b, version=5)
    na = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.05
    nb = torch.randn(k, n, device="cuda", dtype=torch.float16) * 0.05
    g_a.copy_(na)
    g_b.copy_(nb)
    graph.replay()
    torch.cuda.synchronize()
    assert _rel_l2(g_out, torch.matmul(na.float(), nb.float()).half()) < 1e-3
