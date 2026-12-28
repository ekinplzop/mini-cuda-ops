#!/usr/bin/env python3
"""Phase 0 verification gate: PyTorch sm_120, Triton JIT, custom CUDA op, and CUDA Graph."""

import sys
import torch


def main() -> int:
    print("=== PyTorch & GPU Check ===")
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA version    : {torch.version.cuda}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("FAIL: CUDA is not available", file=sys.stderr)
        return 1

    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arches = torch.cuda.get_arch_list()
    print(f"Device          : {dev_name}")
    print(f"Capability      : {cap}")
    print(f"Arch list       : {arches}")
    assert cap == (12, 0), f"Expected sm_120 (12, 0), got {cap}"
    assert "sm_120" in arches, f"'sm_120' missing from torch.cuda.get_arch_list(): {arches}"

    n = 1_048_579
    torch.manual_seed(42)
    a = torch.randn(n, device="cuda", dtype=torch.float32)
    b = torch.randn(n, device="cuda", dtype=torch.float32)
    ref = a + b

    print("\n=== Triton JIT Check ===")
    import triton
    from mini_cuda_ops.triton_ops import triton_smoke_add

    print(f"Triton version  : {triton.__version__}")
    out_triton = triton_smoke_add(a, b)
    torch.cuda.synchronize()
    triton_err = (out_triton - ref).abs().max().item()
    print(f"Triton max err  : {triton_err:.3e} (N={n})")
    assert triton_err == 0.0, f"Triton parity failed: {triton_err}"

    print("\n=== Custom CUDA Op Check ===")
    import mini_cuda_ops

    out_cuda = mini_cuda_ops.smoke_add(a, b)
    torch.cuda.synchronize()
    cuda_err = (out_cuda - ref).abs().max().item()
    print(f"CUDA op max err : {cuda_err:.3e} (N={n})")
    assert cuda_err == 0.0, f"Custom CUDA op parity failed: {cuda_err}"

    print("\n=== CUDA Graph Capture & Replay Check ===")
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

    new_a = torch.randn(n, device="cuda", dtype=torch.float32)
    new_b = torch.randn(n, device="cuda", dtype=torch.float32)
    g_a.copy_(new_a)
    g_b.copy_(new_b)
    graph.replay()
    torch.cuda.synchronize()

    graph_err = (g_out - (new_a + new_b)).abs().max().item()
    print(f"CUDAGraph err   : {graph_err:.3e} (N={n})")
    assert graph_err == 0.0, f"CUDA Graph replay parity failed: {graph_err}"

    print("\nPASS: All Phase 0 verification gates succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
