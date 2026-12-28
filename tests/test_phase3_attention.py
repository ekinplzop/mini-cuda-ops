"""Phase 3 tests: FlashAttention-2 (CUDA & Triton) + GQA Paged Split-KV FlashDecoding."""

import math
import pytest
import torch
import torch.nn.functional as F

import mini_cuda_ops
from mini_cuda_ops.triton_ops import triton_flash_attn_v2


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).norm().item()
    return (af - bf).norm().item() / denom


def _ref_attention_f32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, sm_scale: float
) -> torch.Tensor:
    b, hq, sq, d = q.shape
    _, hk, sk, _ = k.shape
    rep = hq // hk
    kf = k.float().repeat_interleave(rep, dim=1)
    vf = v.float().repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.float(), kf.transpose(-2, -1)) * sm_scale
    if is_causal:
        offset = sk - sq
        qi = torch.arange(sq, device=q.device)[:, None]
        ki = torch.arange(sk, device=q.device)[None, :]
        mask = ki > (qi + offset)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    # Avoid NaN for rows where all keys are masked (e.g. sq > sk with causal)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.matmul(probs, vf)
    return out.to(torch.float16)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize(
    "b,hq,hk,sq,sk",
    [
        (1, 4, 4, 64, 64),
        (1, 12, 2, 128, 128),
        (2, 28, 4, 65, 65),
        (1, 12, 2, 17, 63),
        (1, 28, 4, 129, 129),
        (1, 12, 2, 37, 129),
        (1, 4, 2, 1, 1),
        (1, 28, 4, 513, 513),
        (1, 12, 2, 128, 32),  # sq > sk: causal all-masked rows
    ],
)
def test_flash_attn_v2_cuda_and_triton(
    b: int, hq: int, hk: int, sq: int, sk: int, d: int, is_causal: bool
) -> None:
    torch.manual_seed(123)
    q = torch.randn(b, hq, sq, d, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.float16) * 0.5
    scale = 1.0 / math.sqrt(d)

    ref = _ref_attention_f32(q, k, v, is_causal=is_causal, sm_scale=scale)
    out_cuda = mini_cuda_ops.flash_attn_v2(q, k, v, is_causal=is_causal, sm_scale=scale)
    out_tri = triton_flash_attn_v2(q, k, v, is_causal=is_causal, sm_scale=scale)

    assert torch.isfinite(out_cuda).all(), "CUDA FA2 produced non-finite output"
    assert torch.isfinite(out_tri).all(), "Triton FA2 produced non-finite output"
    err_c = _rel_l2(out_cuda, ref)
    max_c = (out_cuda.float() - ref.float()).abs().max().item()
    err_t = _rel_l2(out_tri, ref)
    max_t = (out_tri.float() - ref.float()).abs().max().item()
    assert err_c < 1e-3 and max_c < 3e-3, f"CUDA FA2 err={err_c:.3e} max={max_c:.3e}"
    assert err_t < 1e-3 and max_t < 3e-3, f"Triton FA2 err={err_t:.3e} max={max_t:.3e}"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("b,hq,hk", [(1, 12, 2), (1, 28, 4), (4, 28, 4)])
@pytest.mark.parametrize("num_splits", [1, 4, 16])
def test_paged_decode_attn_parity(b: int, hq: int, hk: int, d: int, num_splits: int) -> None:
    torch.manual_seed(77)
    block_size = 16
    if b == 1:
        ctx_lens_list = [257]
    else:
        ctx_lens_list = [1, 15, 16, 173]
    max_ctx = max(ctx_lens_list)
    max_blocks_per_seq = (max_ctx + block_size - 1) // block_size + 2
    num_blocks = b * max_blocks_per_seq + 7

    k_cache = torch.zeros(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
    v_cache = torch.zeros(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
    # Shuffled non-contiguous physical block IDs
    perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
    block_table = perm[: b * max_blocks_per_seq].view(b, max_blocks_per_seq).contiguous()
    context_lens = torch.tensor(ctx_lens_list, device="cuda", dtype=torch.int32)

    k_dense = torch.randn(b, hk, max_ctx, d, device="cuda", dtype=torch.float16) * 0.5
    v_dense = torch.randn(b, hk, max_ctx, d, device="cuda", dtype=torch.float16) * 0.5
    for bi in range(b):
        for t in range(ctx_lens_list[bi]):
            lb = t // block_size
            slot = t % block_size
            pb = int(block_table[bi, lb].item())
            k_cache[pb, :, slot, :] = k_dense[bi, :, t, :]
            v_cache[pb, :, slot, :] = v_dense[bi, :, t, :]

    q = torch.randn(b, hq, d, device="cuda", dtype=torch.float16) * 0.5
    scale = 1.0 / math.sqrt(d)
    out = mini_cuda_ops.paged_decode_attn(
        q, k_cache, v_cache, block_table, context_lens, sm_scale=scale, num_splits=num_splits
    )
    assert torch.isfinite(out).all()

    for bi, cl in enumerate(ctx_lens_list):
        ref_i = _ref_attention_f32(
            q[bi : bi + 1].unsqueeze(2),  # [1, Hq, 1, D]
            k_dense[bi : bi + 1, :, :cl, :],
            v_dense[bi : bi + 1, :, :cl, :],
            is_causal=False,
            sm_scale=scale,
        ).squeeze(2)
        err = _rel_l2(out[bi : bi + 1], ref_i)
        max_e = (out[bi : bi + 1].float() - ref_i.float()).abs().max().item()
        assert err < 1e-3 and max_e < 2e-3, f"b={bi} cl={cl} d={d} splits={num_splits} err={err:.3e} max={max_e:.3e}"


def test_paged_kv_update_and_cudagraph() -> None:
    torch.manual_seed(99)
    b, hq, hk, d, block_size = 1, 28, 4, 128, 16
    max_blocks = 8
    num_blocks = 12
    k_cache = torch.zeros(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
    v_cache = torch.zeros(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
    bt = torch.tensor([[7, 2, 11, 0, 5, 9, 3, 1]], device="cuda", dtype=torch.int32)
    pos_gpu = torch.tensor([0], device="cuda", dtype=torch.int32)
    ctx_gpu = torch.tensor([1], device="cuda", dtype=torch.int32)
    gq = torch.randn(b, hq, d, device="cuda", dtype=torch.float16)
    gk = torch.randn(b, hk, d, device="cuda", dtype=torch.float16)
    gv = torch.randn(b, hk, d, device="cuda", dtype=torch.float16)

    def step():
        mini_cuda_ops.paged_kv_cache_update(gk, gv, k_cache, v_cache, bt, pos_gpu)
        return mini_cuda_ops.paged_decode_attn(gq, k_cache, v_cache, bt, ctx_gpu, num_splits=8)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = step()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = step()

    # Reset pool and replay steps 0..33 across block boundaries
    k_cache.zero_()
    v_cache.zero_()
    ks, vs = [], []
    for t in range(34):
        qn = torch.randn(b, hq, d, device="cuda", dtype=torch.float16) * 0.5
        kn = torch.randn(b, hk, d, device="cuda", dtype=torch.float16) * 0.5
        vn = torch.randn(b, hk, d, device="cuda", dtype=torch.float16) * 0.5
        ks.append(kn)
        vs.append(vn)
        gq.copy_(qn)
        gk.copy_(kn)
        gv.copy_(vn)
        pos_gpu.fill_(t)
        ctx_gpu.fill_(t + 1)
        graph.replay()
    torch.cuda.synchronize()
    k_all = torch.stack(ks, dim=2)  # [1, Hkv, 34, D]
    v_all = torch.stack(vs, dim=2)
    ref = _ref_attention_f32(gq.unsqueeze(2), k_all, v_all, is_causal=False, sm_scale=1.0 / math.sqrt(d)).squeeze(2)
    assert torch.isfinite(g_out).all()
    assert _rel_l2(g_out, ref) < 1e-3


def test_phase3_opcheck() -> None:
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float16)
    torch.library.opcheck(torch.ops.mini_cuda_ops.flash_attn_v2, (q, k, v, True, None))

    kc = torch.zeros(4, 2, 16, 64, device="cuda", dtype=torch.float16)
    vc = torch.zeros(4, 2, 16, 64, device="cuda", dtype=torch.float16)
    kn = torch.randn(1, 2, 64, device="cuda", dtype=torch.float16)
    vn = torch.randn(1, 2, 64, device="cuda", dtype=torch.float16)
    bt = torch.tensor([[2, 0, 3, 1]], device="cuda", dtype=torch.int32)
    pg = torch.tensor([5], device="cuda", dtype=torch.int32)
    cl = torch.tensor([6], device="cuda", dtype=torch.int32)
    qd = torch.randn(1, 8, 64, device="cuda", dtype=torch.float16)
    torch.library.opcheck(torch.ops.mini_cuda_ops.paged_kv_cache_update, (kn, vn, kc, vc, bt, pg))
    torch.library.opcheck(torch.ops.mini_cuda_ops.paged_decode_attn, (qd, kc, vc, bt, cl, None, 4))


@pytest.mark.parametrize("num_splits", [1, 4])
def test_paged_decode_outlier_and_unaligned_q(num_splits: int) -> None:
    torch.manual_seed(321)
    b, hq, hk, d, bs, ctx = 1, 28, 4, 128, 16, 64
    num_blocks = 8
    k_cache = torch.randn(num_blocks, hk, bs, d, device="cuda", dtype=torch.float16) * 0.1
    v_cache = torch.randn(num_blocks, hk, bs, d, device="cuda", dtype=torch.float16) * 0.1
    # Simulate Qwen2 Q/K bias outliers (unscaled 2*300*300 = 180000 > FP16 max 65504)
    k_cache[:, :, 0, 0:2] = 300.0
    q_raw = torch.randn(b * hq * d + 1, device="cuda", dtype=torch.float16)[1:].view(b, hq, d)
    q_raw[:, :, 0:2] = 300.0
    bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).unsqueeze(0)
    ctx_lens = torch.tensor([ctx], device="cuda", dtype=torch.int32)
    out = mini_cuda_ops.paged_decode_attn(q_raw, k_cache, v_cache, bt, ctx_lens, num_splits=num_splits)
    assert torch.isfinite(out).all()

    # Edge case: ctx_len == 0 produces exact zeros without NaN
    ctx_zero = torch.tensor([0], device="cuda", dtype=torch.int32)
    out_z = mini_cuda_ops.paged_decode_attn(q_raw, k_cache, v_cache, bt, ctx_zero, num_splits=num_splits)
    assert torch.isfinite(out_z).all() and (out_z == 0).all()


def test_triton_flash_attn_v2_cudagraph() -> None:
    torch.manual_seed(55)
    q = torch.randn(1, 12, 128, 128, device="cuda", dtype=torch.float16) * 0.5
    k = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16) * 0.5
    v = torch.randn(1, 2, 128, 128, device="cuda", dtype=torch.float16) * 0.5
    ref = _ref_attention_f32(q, k, v, is_causal=True, sm_scale=1.0 / math.sqrt(128))
    # Capture without prior warmup cache hit -> must NOT call autotune during capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = triton_flash_attn_v2(q, k, v, is_causal=True)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = triton_flash_attn_v2(q, k, v, is_causal=True)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(g_out).all() and _rel_l2(g_out, ref) < 1e-3
