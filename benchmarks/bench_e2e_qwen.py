#!/usr/bin/env python3
"""End-to-end Qwen2.5 verification: eager FP16 vs W4A16 (no graph) vs W4A16 (CUDA Graph)."""

import argparse
import gc
import json
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from mini_cuda_ops.models.qwen2_runner import Qwen2Runner

PPL_TEXT = (
    "Large language model inference splits into two distinct phases: compute-bound prefill "
    "and memory-bandwidth-bound autoregressive decode. On modern GPUs with GDDR7 memory, "
    "quantizing weights to 4-bit integers drastically reduces DRAM traffic per generated token, "
    "while CUDA Graphs eliminate host-side Python launch overhead.\n"
    "大语言模型推理可分为两个阶段：计算受限的 Prefill（预填充）和显存带宽受限的 Decode（自回归解码）。"
    "通过 W4A16 分组量化与算子融合（RMSNorm、RoPE、SwiGLU），可以大幅减少全局显存读写并逼近物理带宽上限。"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--output", default="benchmarks/results/e2e_qwen1.5b.json")
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--quantize-lm-head", action="store_true")
    args = ap.parse_args()

    model_dir = args.model_dir if args.model_dir else snapshot_download(args.model, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "用三句话解释为什么 LLM Decode 是 Memory-Bound 的？"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    ppl_ids = tok.encode(PPL_TEXT, add_special_tokens=False)
    print(f"Model: {args.model} | prompt_len={len(prompt_ids)} | ppl_tokens={len(ppl_ids)}")

    modes = ["custom_w4a16_no_graph", "custom_w4a16_cudagraph", "custom_w4a16_paged_cudagraph"]
    if not args.skip_fp16:
        modes.insert(0, "eager_fp16")

    summary = {"model": args.model, "prompt_len": len(prompt_ids), "ppl_tokens": len(ppl_ids), "modes": {}}
    ref_ids = None
    ref_ppl = None

    for mode in modes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        runner = Qwen2Runner(model_dir, mode=mode, max_seq_len=512, quantize_lm_head=args.quantize_lm_head)
        ppl = runner.eval_ppl(ppl_ids)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Warmup generation once before timing
        _, _, _ = runner.generate_greedy(prompt_ids, max_new_tokens=16)
        gen_ids, tok_s, decode_ms = runner.generate_greedy(prompt_ids, max_new_tokens=args.max_new_tokens)
        gen_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_gb = max(peak_gb, gen_peak_gb)
        text = tok.decode(gen_ids, skip_special_tokens=True)

        if ref_ids is None:
            ref_ids = gen_ids
            ref_ppl = ppl
        prefix_match = 0
        for a, b in zip(gen_ids, ref_ids):
            if a == b:
                prefix_match += 1
            else:
                break
        ppl_diff_pct = 100.0 * (ppl - ref_ppl) / ref_ppl if ref_ppl else 0.0

        print(f"\n=== Mode: {mode} ===")
        print(f"Decode tok/s   : {tok_s:.2f} ({decode_ms:.2f} ms for {args.max_new_tokens - 1} steps)")
        print(f"Peak VRAM      : {peak_gb:.2f} GiB (gen-only: {gen_peak_gb:.2f} GiB)")
        print(f"Bilingual PPL  : {ppl:.4f} (diff vs first: {ppl_diff_pct:+.2f}%)")
        print(f"Greedy prefix  : {prefix_match}/{len(gen_ids)} match")
        print(f"Sample output  : {text[:220]!r}")

        summary["modes"][mode] = {
            "tok_s": tok_s,
            "decode_ms": decode_ms,
            "peak_vram_gib": peak_gb,
            "gen_peak_vram_gib": gen_peak_gb,
            "bilingual_ppl": ppl,
            "ppl_diff_pct": ppl_diff_pct,
            "greedy_prefix_match": prefix_match,
            "sample_output": text,
        }
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved E2E summary to {args.output}")


if __name__ == "__main__":
    main()
