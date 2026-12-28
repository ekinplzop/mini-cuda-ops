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
    ref = torch.matmul(a.double(), b.double()).half() if m <= 512 else torch.matmul(a.float(), b.float()).half()
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) < 1e-3, f"v{version} ({m},{n},{k}) rel_l2={_rel_l2(out, ref):.3e}"
    assert (out.float() - ref.float()).abs().max().item() < 1e-2


@pytest.mark.parametrize("m,n,k", [(256, 256, 256), (1024, 3584, 3584)])
def test_hgemm_bf16_v5_parity(m: int, n: int, k: int) -> None:
    torch.manual_seed(1)
    scale = 0.5 / ((k / 16.0) ** 0.5)
    a = (torch.rand(m, k, device="cuda", dtype=torch.bfloat16) * 2 - 1) * scale
    b = (torch.rand(k, n, device="cuda", dtype=torch.bfloat16) * 2 - 1) * scale
    out = mini_cuda_ops.hgemm(a, b, version=5)
    ref = torch.matmul(a.double(), b.double()).bfloat16() if m <= 256 else torch.matmul(a.float(), b.float()).bfloat16()
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) < 1e-2
    assert (out.float() - ref.float()).abs().max().item() < 5e-2


@pytest.mark.parametrize(
    "dtype,tol_l2,tol_abs",
    [
        (torch.float16, 1e-3, 1e-2),
        (torch.bfloat16, 1e-2, 5e-2),
    ],
)
@pytest.mark.parametrize(
    "m,n,k",
    [
        (64, 136, 24),   # % 8 == 0 but % 32 != 0 / % 128 != 0 (v5 internal tail predicates)
        (129, 130, 130), # non-multiple of 8 (fallback path + non-16B rows)
        (128, 129, 64),  # odd N (epilogue last column + non-4B aligned rows)
        (0, 128, 128),   # zero M
        (128, 0, 128),   # zero N
        (128, 128, 0),   # zero K
    ],
)
def test_hgemm_edge_shapes(dtype: torch.dtype, tol_l2: float, tol_abs: float, m: int, n: int, k: int) -> None:
    torch.manual_seed(7)
    scale = 0.5 / ((max(k, 1) / 16.0) ** 0.5)
    a = (torch.rand(m, k, device="cuda", dtype=dtype) * 2 - 1) * scale
    b = (torch.rand(k, n, device="cuda", dtype=dtype) * 2 - 1) * scale
    out = mini_cuda_ops.hgemm(a, b, version=5)
    assert out.shape == (m, n)
    if m == 0 or n == 0:
        return
    if k == 0:
        assert torch.all(out == 0)
        return
    ref = torch.matmul(a.double(), b.double()).to(dtype)
    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) < tol_l2
    assert (out.float() - ref.float()).abs().max().item() < tol_abs


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hgemm_unaligned_storage_offset(dtype: torch.dtype) -> None:
    m, n, k = 128, 128, 128
    buf = torch.randn(m * k + 1, device="cuda", dtype=dtype) * 0.05
    a = buf[1:].view(m, k)
    b = torch.randn(k, n, device="cuda", dtype=dtype) * 0.05
    assert a.is_contiguous() and (a.data_ptr() % 16 != 0)
    out = mini_cuda_ops.hgemm(a, b, version=5)
    ref = torch.matmul(a.double(), b.double()).to(dtype)
    assert torch.isfinite(out).all()
    tol_l2 = 1e-3 if dtype == torch.float16 else 1e-2
    assert _rel_l2(out, ref) < tol_l2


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
    assert torch.isfinite(g_out).all()
    assert _rel_l2(g_out, torch.matmul(na.double(), nb.double()).half()) < 1e-3


def test_opcheck_contracts() -> None:
    sa = torch.randn(1024, device="cuda", dtype=torch.float32)
    sb = torch.randn(1024, device="cuda", dtype=torch.float32)
    torch.library.opcheck(torch.ops.mini_cuda_ops.smoke_add, (sa, sb))

    a16 = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.05
    b16 = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.05
    torch.library.opcheck(torch.ops.mini_cuda_ops.hgemm, (a16, b16, 5))

    abf = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.05
    bbf = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.05
    torch.library.opcheck(torch.ops.mini_cuda_ops.hgemm, (abf, bbf, 5))
