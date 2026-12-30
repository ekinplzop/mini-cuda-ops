import pytest
import torch
import torch.nn.functional as F

import mini_cuda_ops
from mini_cuda_ops.triton_ops import (
    triton_fused_add_rms_norm,
    triton_fused_rope,
    triton_fused_swiglu,
    triton_rms_norm,
)


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    d = (out.float() - ref.float()).norm().item()
    r = ref.float().norm().item()
    return d / r if r > 0 else d


def test_w4a16_pack_dequant_roundtrip() -> None:
    torch.manual_seed(0)
    n, k = 1536, 1536
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
    qw, scales = mini_cuda_ops.w4a16_pack(w)
    w_dq = mini_cuda_ops.w4a16_dequant(qw, scales)
    assert qw.shape == (n, k // 8) and scales.shape == (n, k // 128)
    assert torch.isfinite(w_dq).all()
    # 4-bit symmetric quantization error on Gaussian weights is typically ~7-12%.
    err = _rel_l2(w_dq, w)
    assert err < 0.16, f"W4A16 roundtrip error too high: {err:.4f}"


@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("n,k,with_bias", [(512, 3584, False), (3584, 3584, True), (3585, 1536, True)])
def test_w4a16_gemv_parity(m: int, n: int, k: int, with_bias: bool) -> None:
    torch.manual_seed(42)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.2
    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.1 if with_bias else None

    qw, scales = mini_cuda_ops.w4a16_pack(w)
    w_dq = mini_cuda_ops.w4a16_dequant(qw, scales)
    out = mini_cuda_ops.w4a16_gemv(x, qw, scales, bias)
    ref = torch.matmul(x.float(), w_dq.float().t())
    if bias is not None:
        ref = ref + bias.float()
    ref = ref.half()

    assert torch.isfinite(out).all()
    assert _rel_l2(out, ref) < 1e-3, f"m={m} n={n} k={k} bias={with_bias} rel_l2={_rel_l2(out, ref):.3e}"


@pytest.mark.parametrize("hidden", [128, 1536, 3584, 3587])
def test_rmsnorm_cuda_and_triton(hidden: int) -> None:
    torch.manual_seed(2)
    x = torch.randn(4, hidden, device="cuda", dtype=torch.float16)
    r = torch.randn(4, hidden, device="cuda", dtype=torch.float16)
    w = torch.randn(hidden, device="cuda", dtype=torch.float16)
    eps = 1e-6

    def ref_norm(t):
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).half()

    ref = ref_norm(x)
    assert _rel_l2(mini_cuda_ops.rms_norm(x, w, eps), ref) < 2e-3
    assert _rel_l2(triton_rms_norm(x, w, eps), ref) < 2e-3

    ref_res = (x + r).half()
    ref_n = ref_norm(x.float() + r.float())
    nc, rc = mini_cuda_ops.fused_add_rms_norm(x, r, w, eps)
    nt, rt = triton_fused_add_rms_norm(x, r, w, eps)
    assert _rel_l2(rc, ref_res) < 1e-3 and _rel_l2(nc, ref_n) < 2e-3
    assert _rel_l2(rt, ref_res) < 1e-3 and _rel_l2(nt, ref_n) < 2e-3


def test_fused_rope_cuda_and_triton() -> None:
    torch.manual_seed(3)
    t, hq, hk, d = 16, 12, 2, 128
    q = torch.randn(t, hq, d, device="cuda", dtype=torch.float16)
    k = torch.randn(t, hk, d, device="cuda", dtype=torch.float16)
    ang = torch.randn(64, d // 2, device="cuda", dtype=torch.float32)
    cos_c, sin_c = torch.cos(ang), torch.sin(ang)
    pos = torch.randint(0, 64, (t,), device="cuda", dtype=torch.int32)

    c, s = cos_c[pos].unsqueeze(1), sin_c[pos].unsqueeze(1)
    hd = d // 2
    q_ref = torch.cat([q[..., :hd].float() * c - q[..., hd:].float() * s,
                       q[..., hd:].float() * c + q[..., :hd].float() * s], dim=-1).half()
    k_ref = torch.cat([k[..., :hd].float() * c - k[..., hd:].float() * s,
                       k[..., hd:].float() * c + k[..., :hd].float() * s], dim=-1).half()

    qc, kc = mini_cuda_ops.fused_rope(q, k, cos_c, sin_c, pos)
    qt, kt = triton_fused_rope(q, k, cos_c, sin_c, pos)
    assert _rel_l2(qc, q_ref) < 2e-3 and _rel_l2(kc, k_ref) < 2e-3
    assert _rel_l2(qt, q_ref) < 2e-3 and _rel_l2(kt, k_ref) < 2e-3


@pytest.mark.parametrize("n", [0, 1, 7, 1023, 18944, 18947])
def test_fused_swiglu_cuda_and_triton(n: int) -> None:
    torch.manual_seed(4)
    g = torch.randn(n, device="cuda", dtype=torch.float16)
    u = torch.randn(n, device="cuda", dtype=torch.float16)
    ref = (F.silu(g.float()) * u.float()).half()
    assert _rel_l2(mini_cuda_ops.fused_swiglu(g, u), ref) < 3e-3
    assert _rel_l2(triton_fused_swiglu(g, u), ref) < 3e-3


def test_phase2_opcheck() -> None:
    w = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.05
    qw, scales = mini_cuda_ops.w4a16_pack(w)
    x = torch.randn(1, 128, device="cuda", dtype=torch.float16) * 0.1
    rw = torch.randn(128, device="cuda", dtype=torch.float16)
    res = torch.randn(1, 128, device="cuda", dtype=torch.float16)
    q = torch.randn(2, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 2, 64, device="cuda", dtype=torch.float16)
    cos_c = torch.ones(16, 32, device="cuda", dtype=torch.float32)
    sin_c = torch.zeros(16, 32, device="cuda", dtype=torch.float32)
    pos = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    torch.library.opcheck(torch.ops.mini_cuda_ops.w4a16_pack, (w,))
    torch.library.opcheck(torch.ops.mini_cuda_ops.w4a16_dequant, (qw, scales))
    torch.library.opcheck(torch.ops.mini_cuda_ops.w4a16_gemv, (x, qw, scales, None))
    torch.library.opcheck(torch.ops.mini_cuda_ops.rms_norm, (x, rw, 1e-6))
    torch.library.opcheck(torch.ops.mini_cuda_ops.fused_add_rms_norm, (x, res, rw, 1e-6))
    torch.library.opcheck(torch.ops.mini_cuda_ops.fused_rope, (q, k, cos_c, sin_c, pos))
    torch.library.opcheck(torch.ops.mini_cuda_ops.fused_swiglu, (x, res))
    kc = torch.zeros(1, 2, 16, 64, device="cuda", dtype=torch.float16)
    vc = torch.zeros(1, 2, 16, 64, device="cuda", dtype=torch.float16)
    kn = torch.randn(1, 2, 64, device="cuda", dtype=torch.float16)
    vn = torch.randn(1, 2, 64, device="cuda", dtype=torch.float16)
    am = torch.full((16,), -1e4, device="cuda", dtype=torch.float16)
    pg = torch.tensor([3], device="cuda", dtype=torch.int32)
    torch.library.opcheck(torch.ops.mini_cuda_ops.kv_cache_update, (kn, vn, kc, vc, am, pg))


def test_phase2_decoder_cudagraph() -> None:
    d, inter, hq, hk, hd = 256, 512, 4, 2, 64
    qw_q, s_q = mini_cuda_ops.w4a16_pack(torch.randn(d, d, device="cuda", dtype=torch.float16) * 0.05)
    qw_g, s_g = mini_cuda_ops.w4a16_pack(torch.randn(inter, d, device="cuda", dtype=torch.float16) * 0.05)
    qw_u, s_u = mini_cuda_ops.w4a16_pack(torch.randn(inter, d, device="cuda", dtype=torch.float16) * 0.05)
    qw_d, s_d = mini_cuda_ops.w4a16_pack(torch.randn(d, inter, device="cuda", dtype=torch.float16) * 0.05)
    rn1 = torch.ones(d, device="cuda", dtype=torch.float16)
    rn2 = torch.ones(d, device="cuda", dtype=torch.float16)
    cos_c = torch.ones(16, hd // 2, device="cuda", dtype=torch.float32)
    sin_c = torch.zeros(16, hd // 2, device="cuda", dtype=torch.float32)
    pos = torch.tensor([0], device="cuda", dtype=torch.int32)
    k_cache = torch.zeros(1, hk, 16, hd, device="cuda", dtype=torch.float16)
    v_cache = torch.zeros(1, hk, 16, hd, device="cuda", dtype=torch.float16)
    mask = torch.full((1, 1, 1, 16), -1e4, device="cuda", dtype=torch.float16)
    gx = torch.randn(1, d, device="cuda", dtype=torch.float16)

    def step():
        h = mini_cuda_ops.rms_norm(gx, rn1, 1e-6)
        q = mini_cuda_ops.w4a16_gemv(h, qw_q, s_q)
        k_new = q[:, : hk * hd].view(1, hk, hd)
        v_new = q[:, hk * hd : 2 * hk * hd].view(1, hk, hd)
        q_r, k_r = mini_cuda_ops.fused_rope(q.view(1, hq, hd), k_new, cos_c, sin_c, pos)
        mini_cuda_ops.kv_cache_update(k_r, v_new, k_cache, v_cache, mask, pos)
        n2, r2 = mini_cuda_ops.fused_add_rms_norm(q_r.view(1, d), gx, rn2, 1e-6)
        g = mini_cuda_ops.w4a16_gemv(n2, qw_g, s_g)
        u = mini_cuda_ops.w4a16_gemv(n2, qw_u, s_u)
        act = mini_cuda_ops.fused_swiglu(g, u)
        return mini_cuda_ops.w4a16_gemv(act, qw_d, s_d) + r2

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = step()
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = step()

    pos.fill_(2)
    gx.copy_(torch.randn(1, d, device="cuda", dtype=torch.float16))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(g_out).all()


@pytest.mark.parametrize("outlier", [9000.0, 50000.0])
def test_w4a16_gemv_outlier_activation(outlier: float) -> None:
    w = torch.full((128, 128), -0.014, device="cuda", dtype=torch.float16)
    qw, scales = mini_cuda_ops.w4a16_pack(w)
    w_dq = mini_cuda_ops.w4a16_dequant(qw, scales)

    x = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    x[0, 0] = outlier
    y = mini_cuda_ops.w4a16_gemv(x, qw, scales)
    ref = torch.matmul(x.float(), w_dq.float().t()).half()
    assert torch.isfinite(y).all(), f"Non-finite output for outlier={outlier}"
    assert _rel_l2(y, ref) < 1e-2, f"rel_l2={_rel_l2(y, ref):.3e} for outlier={outlier}"


def test_w4a16_gemv_unaligned_slice_and_empty() -> None:
    from mini_cuda_ops.quantize import W4A16Linear
    w = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.05
    lin = W4A16Linear(w, use_custom_hgemm=True)
    # Non-16B-aligned contiguous slice view of x
    buf = torch.randn(1, 130, device="cuda", dtype=torch.float16)
    x_unaligned = buf[:, 1:129]  # contiguous 1x128, offset 2 bytes
    y = mini_cuda_ops.w4a16_gemv(x_unaligned, lin.qweight, lin.scales)
    ref = torch.matmul(x_unaligned.float(), mini_cuda_ops.w4a16_dequant(lin.qweight, lin.scales).float().t()).half()
    assert torch.isfinite(y).all() and _rel_l2(y, ref) < 1e-3

    # Empty M=0 fast return
    x_empty = torch.empty(0, 128, device="cuda", dtype=torch.float16)
    y_empty = lin.forward(x_empty)
    assert y_empty.shape == (0, 128)


def test_rope_and_kv_cache_oob_positions() -> None:
    q = torch.randn(2, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 2, 64, device="cuda", dtype=torch.float16)
    cos_c = torch.ones(16, 32, device="cuda", dtype=torch.float32)
    sin_c = torch.zeros(16, 32, device="cuda", dtype=torch.float32)
    pos_oob = torch.tensor([-1, 16], device="cuda", dtype=torch.int32)
    q0, k0 = q.clone(), k.clone()
    qc, kc = mini_cuda_ops.fused_rope(q, k, cos_c, sin_c, pos_oob)
    qt, kt = triton_fused_rope(q, k, cos_c, sin_c, pos_oob)
    torch.cuda.synchronize()
    assert torch.equal(qc, q0) and torch.equal(kc, k0)
    assert torch.equal(qt, q0) and torch.equal(kt, k0)

    k_cache = torch.zeros(1, 2, 16, 64, device="cuda", dtype=torch.float16)
    v_cache = torch.zeros(1, 2, 16, 64, device="cuda", dtype=torch.float16)
    mask = torch.full((16,), -1e4, device="cuda", dtype=torch.float16)
    kn = torch.ones(1, 2, 64, device="cuda", dtype=torch.float16)
    vn = torch.ones(1, 2, 64, device="cuda", dtype=torch.float16)
    for bad in (-1, 16, 999):
        pg = torch.tensor([bad], device="cuda", dtype=torch.int32)
        mini_cuda_ops.kv_cache_update(kn, vn, k_cache, v_cache, mask, pg)
    torch.cuda.synchronize()
    assert (k_cache == 0).all() and (v_cache == 0).all() and (mask == -1e4).all()


def test_w4a16_gemv_full_microblock_outlier() -> None:
    w = torch.full((128, 128), -0.014, device="cuda", dtype=torch.float16)
    qw, scales = mini_cuda_ops.w4a16_pack(w)
    w_dq = mini_cuda_ops.w4a16_dequant(qw, scales)

    # Fill all 16 lanes of a microblock (and 32 consecutive elements) with FP16_MAX
    for count in (16, 32):
        x = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
        x[0, :count] = torch.finfo(torch.float16).max
        y = mini_cuda_ops.w4a16_gemv(x, qw, scales)
        ref = torch.matmul(x.float(), w_dq.float().t()).half()
        assert torch.isfinite(ref).all()
        assert torch.isfinite(y).all(), f"Non-finite output for count={count} FP16_MAX microblock"
        assert _rel_l2(y, ref) < 1e-2, f"rel_l2={_rel_l2(y, ref):.3e} for count={count}"


def test_triton_phase2_input_validation() -> None:
    q = torch.randn(4, 8, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(4, 2, 64, device="cuda", dtype=torch.float16)
    cos_c = torch.ones(16, 32, device="cuda", dtype=torch.float32)
    sin_c = torch.zeros(16, 32, device="cuda", dtype=torch.float32)
    pos_ok = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    pos_short = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError):
        triton_fused_rope(q, k, cos_c, sin_c, pos_short)
    with pytest.raises(ValueError):
        triton_fused_rope(q, k, cos_c[:, :16].contiguous(), sin_c[:, :16].contiguous(), pos_ok)
    with pytest.raises(ValueError):
        triton_fused_rope(q, k, cos_c, sin_c, pos_ok.to(torch.int64))
    with pytest.raises(ValueError):
        triton_fused_rope(q.transpose(0, 1), k.transpose(0, 1), cos_c, sin_c, pos_ok)

    x = torch.randn(2, 128, device="cuda", dtype=torch.float16)
    w_ok = torch.ones(128, device="cuda", dtype=torch.float16)
    w_short = torch.ones(64, device="cuda", dtype=torch.float16)
    r_short = torch.ones(2, 64, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError):
        triton_rms_norm(x, w_short)
    with pytest.raises(ValueError):
        triton_rms_norm(x.float(), w_ok)
    with pytest.raises(ValueError):
        triton_fused_add_rms_norm(x, r_short, w_ok)
    with pytest.raises(ValueError):
        triton_fused_swiglu(x, r_short)
    with pytest.raises(ValueError):
        triton_fused_swiglu(x.float(), x.float())
