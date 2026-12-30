"""Lightweight Qwen2.5 runner supporting eager FP16, W4A16 (no graph), W4A16 + CUDA Graph,
and full-stack Phase 3 W4A16 + FlashAttention-2 + GQA Paged Split-KV Decode + CUDA Graph."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from safetensors import safe_open

import mini_cuda_ops
from mini_cuda_ops.quantize import W4A16Linear


def _load_safetensors_map(model_dir: Path) -> Dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text())
        return {k: model_dir / v for k, v in data["weight_map"].items()}
    single = model_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


class _FP16Linear:
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        self.weight = weight.cuda().to(torch.float16).contiguous()
        self.bias = bias.cuda().to(torch.float16).contiguous() if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class Qwen2Runner:
    """Minimal, self-contained Qwen2.5 inference runner with streaming W4A16 loading."""

    BLOCK_SIZE = 16

    def __init__(
        self,
        model_dir: str,
        mode: str = "custom_w4a16_paged_cudagraph",
        max_seq_len: int = 1024,
        quantize_lm_head: bool = False,
        paged_num_splits: int = 0,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("Qwen2Runner requires CUDA")
        assert mode in (
            "eager_fp16",
            "custom_w4a16_no_graph",
            "custom_w4a16_cudagraph",
            "custom_w4a16_paged_cudagraph",
        )
        self.model_dir = Path(model_dir)
        self.mode = mode
        self.use_w4 = mode != "eager_fp16"
        self.use_graph = mode in ("custom_w4a16_cudagraph", "custom_w4a16_paged_cudagraph")
        self.use_paged = mode == "custom_w4a16_paged_cudagraph"
        self.max_seq_len = max_seq_len
        self.quantize_lm_head = quantize_lm_head
        if paged_num_splits > 0:
            self.paged_num_splits = paged_num_splits
        else:
            # Avoid over-splitting short sequences while still saturating SMs
            self.paged_num_splits = max(1, min(16, (self.max_seq_len + 63) // 64))

        cfg = json.loads((self.model_dir / "config.json").read_text())
        self.num_layers = cfg["num_hidden_layers"]
        self.hidden = cfg["hidden_size"]
        self.inter = cfg["intermediate_size"]
        self.num_q_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.hidden // self.num_q_heads
        self.vocab_size = cfg["vocab_size"]
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.tie_word_embeddings = bool(cfg.get("tie_word_embeddings", True))

        wmap = _load_safetensors_map(self.model_dir)
        open_handles = {}

        def get_tensor(name: str) -> Optional[torch.Tensor]:
            p = wmap.get(name)
            if p is None:
                return None
            if p not in open_handles:
                open_handles[p] = safe_open(str(p), framework="pt", device="cpu")
            return open_handles[p].get_tensor(name)

        def make_lin(prefix: str, with_bias: bool = False):
            w = get_tensor(f"{prefix}.weight").to(torch.float16)
            b = get_tensor(f"{prefix}.bias") if with_bias else None
            if b is not None:
                b = b.to(torch.float16)
            if self.use_w4 and (w.shape[1] % 128 == 0):
                return W4A16Linear(w, b, use_custom_hgemm=True)
            return _FP16Linear(w, b)

        self.embed_tokens = get_tensor("model.embed_tokens.weight").to(device="cuda", dtype=torch.float16).contiguous()
        self.final_norm = get_tensor("model.norm.weight").to(device="cuda", dtype=torch.float16).contiguous()
        if self.tie_word_embeddings or "lm_head.weight" not in wmap:
            self.lm_head = _FP16Linear(self.embed_tokens)
        else:
            lm_w = get_tensor("lm_head.weight").to(torch.float16)
            if self.use_w4 and quantize_lm_head and (lm_w.shape[1] % 128 == 0):
                self.lm_head = W4A16Linear(lm_w, use_custom_hgemm=True)
            else:
                self.lm_head = _FP16Linear(lm_w)

        self.layers = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}"
            self.layers.append(
                {
                    "in_norm": get_tensor(f"{p}.input_layernorm.weight").to(device="cuda", dtype=torch.float16).contiguous(),
                    "post_norm": get_tensor(f"{p}.post_attention_layernorm.weight").to(device="cuda", dtype=torch.float16).contiguous(),
                    "q": make_lin(f"{p}.self_attn.q_proj", with_bias=True),
                    "k": make_lin(f"{p}.self_attn.k_proj", with_bias=True),
                    "v": make_lin(f"{p}.self_attn.v_proj", with_bias=True),
                    "o": make_lin(f"{p}.self_attn.o_proj", with_bias=False),
                    "gate": make_lin(f"{p}.mlp.gate_proj", with_bias=False),
                    "up": make_lin(f"{p}.mlp.up_proj", with_bias=False),
                    "down": make_lin(f"{p}.mlp.down_proj", with_bias=False),
                }
            )
        open_handles.clear()

        # Precompute FP32 NeoX RoPE cos/sin caches
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device="cuda", dtype=torch.float32) / self.head_dim)
        )
        t = torch.arange(self.max_seq_len, device="cuda", dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.cos_cache = torch.cos(freqs).contiguous()
        self.sin_cache = torch.sin(freqs).contiguous()

        # Pre-allocate KV caches (dense for Phase 2 modes, paged block pool for Phase 3 mode)
        if self.use_paged:
            self.num_blocks = (self.max_seq_len + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE
            self.k_pools = [
                torch.zeros(self.num_blocks, self.num_kv_heads, self.BLOCK_SIZE, self.head_dim, device="cuda", dtype=torch.float16)
                for _ in range(self.num_layers)
            ]
            self.v_pools = [
                torch.zeros(self.num_blocks, self.num_kv_heads, self.BLOCK_SIZE, self.head_dim, device="cuda", dtype=torch.float16)
                for _ in range(self.num_layers)
            ]
            self.block_table = torch.arange(self.num_blocks, device="cuda", dtype=torch.int32).view(1, self.num_blocks).contiguous()
            self.g_ctx_len = torch.ones((1,), device="cuda", dtype=torch.int32)
            self.k_caches = None
            self.v_caches = None
            self.attn_mask = None
        else:
            self.k_caches = [
                torch.zeros(1, self.num_kv_heads, self.max_seq_len, self.head_dim, device="cuda", dtype=torch.float16)
                for _ in range(self.num_layers)
            ]
            self.v_caches = [
                torch.zeros(1, self.num_kv_heads, self.max_seq_len, self.head_dim, device="cuda", dtype=torch.float16)
                for _ in range(self.num_layers)
            ]
            self.attn_mask = torch.full((1, 1, 1, self.max_seq_len), -1.0e4, device="cuda", dtype=torch.float16)
            self.k_pools = None
            self.v_pools = None
            self.block_table = None
            self.g_ctx_len = None

        self.g_token = torch.zeros((1,), device="cuda", dtype=torch.int64)
        self.g_pos = torch.zeros((1,), device="cuda", dtype=torch.int32)
        self.g_logits = None
        self.decode_graph = None

    def reset_kv(self) -> None:
        if self.use_paged:
            for kp, vp in zip(self.k_pools, self.v_pools):
                kp.zero_()
                vp.zero_()
        else:
            self.attn_mask.fill_(-1.0e4)
            for kc, vc in zip(self.k_caches, self.v_caches):
                kc.zero_()
                vc.zero_()

    def _eager_rms_norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(torch.float16) * w

    def _eager_rope(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        c = self.cos_cache[pos].unsqueeze(1)
        s = self.sin_cache[pos].unsqueeze(1)
        hd = self.head_dim // 2
        q0, q1 = q[..., :hd].float(), q[..., hd:].float()
        k0, k1 = k[..., :hd].float(), k[..., hd:].float()
        qo = torch.cat([q0 * c - q1 * s, q1 * c + q0 * s], dim=-1).to(torch.float16)
        ko = torch.cat([k0 * c - k1 * s, k1 * c + k0 * s], dim=-1).to(torch.float16)
        return qo, ko

    def _write_prefill_to_paged_pool(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, seq_len: int) -> None:
        # k, v: [seq_len, H_kv, D] -> k_pools[i]: [num_blocks, H_kv, BLOCK_SIZE, D]
        full_blocks = seq_len // self.BLOCK_SIZE
        rem = seq_len % self.BLOCK_SIZE
        kt = k.transpose(0, 1).contiguous()  # [H_kv, seq_len, D]
        vt = v.transpose(0, 1).contiguous()
        if full_blocks > 0:
            n_full = full_blocks * self.BLOCK_SIZE
            kb = kt[:, :n_full, :].view(self.num_kv_heads, full_blocks, self.BLOCK_SIZE, self.head_dim).transpose(0, 1)
            vb = vt[:, :n_full, :].view(self.num_kv_heads, full_blocks, self.BLOCK_SIZE, self.head_dim).transpose(0, 1)
            self.k_pools[layer_idx][:full_blocks].copy_(kb)
            self.v_pools[layer_idx][:full_blocks].copy_(vb)
        if rem > 0:
            self.k_pools[layer_idx][full_blocks, :, :rem, :].copy_(kt[:, full_blocks * self.BLOCK_SIZE :, :])
            self.v_pools[layer_idx][full_blocks, :, :rem, :].copy_(vt[:, full_blocks * self.BLOCK_SIZE :, :])

    def _forward_prefill(self, input_ids: torch.Tensor, last_token_only: bool = False) -> torch.Tensor:
        self.reset_kv()
        seq_len = input_ids.numel()
        if seq_len > self.max_seq_len:
            raise ValueError(f"prefill seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")
        pos = torch.arange(seq_len, device="cuda", dtype=torch.int32)
        if not self.use_paged:
            self.attn_mask[:, :, :, :seq_len] = 0.0
        h = F.embedding(input_ids, self.embed_tokens)  # [S, hidden]

        for i, l in enumerate(self.layers):
            res = h
            hn = mini_cuda_ops.rms_norm(h, l["in_norm"], self.rms_eps) if self.use_w4 else self._eager_rms_norm(h, l["in_norm"])
            q = l["q"].forward(hn).view(seq_len, self.num_q_heads, self.head_dim)
            k = l["k"].forward(hn).view(seq_len, self.num_kv_heads, self.head_dim)
            v = l["v"].forward(hn).view(seq_len, self.num_kv_heads, self.head_dim)
            if self.use_w4:
                q, k = mini_cuda_ops.fused_rope(q, k, self.cos_cache, self.sin_cache, pos)
            else:
                q, k = self._eager_rope(q, k, pos)

            if self.use_paged:
                self._write_prefill_to_paged_pool(i, k, v, seq_len)
                qh = q.transpose(0, 1).unsqueeze(0).contiguous()  # [1, Hq, S, D]
                kh = k.transpose(0, 1).unsqueeze(0).contiguous()  # [1, Hkv, S, D]
                vh = v.transpose(0, 1).unsqueeze(0).contiguous()
                attn = mini_cuda_ops.flash_attn_v2(qh, kh, vh, is_causal=True)
            else:
                self.k_caches[i][0, :, :seq_len, :] = k.transpose(0, 1)
                self.v_caches[i][0, :, :seq_len, :] = v.transpose(0, 1)
                rep = self.num_q_heads // self.num_kv_heads
                qh = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, S, D]
                kh = k.transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1)
                vh = v.transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1)
                attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
            attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(seq_len, self.hidden)
            o = l["o"].forward(attn_out)

            if self.use_w4:
                hn2, res2 = mini_cuda_ops.fused_add_rms_norm(o, res, l["post_norm"], self.rms_eps)
                g = l["gate"].forward(hn2)
                u = l["up"].forward(hn2)
                act = mini_cuda_ops.fused_swiglu(g, u)
                h = l["down"].forward(act) + res2
            else:
                res2 = o + res
                hn2 = self._eager_rms_norm(res2, l["post_norm"])
                act = F.silu(l["gate"].forward(hn2).float()).mul(l["up"].forward(hn2).float()).to(torch.float16)
                h = l["down"].forward(act) + res2

        if last_token_only:
            h_last = mini_cuda_ops.rms_norm(h[-1:], self.final_norm, self.rms_eps) if self.use_w4 else self._eager_rms_norm(h[-1:], self.final_norm)
            return self.lm_head.forward(h_last)  # [1, vocab] -> hits w4a16_gemv directly, zero dequant peak
        h = mini_cuda_ops.rms_norm(h, self.final_norm, self.rms_eps) if self.use_w4 else self._eager_rms_norm(h, self.final_norm)
        return self.lm_head.forward(h)  # [S, vocab]

    def _decode_step_impl(self, token_id: torch.Tensor, pos_gpu: torch.Tensor) -> torch.Tensor:
        h = F.embedding(token_id, self.embed_tokens)  # [1, hidden]
        for i, l in enumerate(self.layers):
            res = h
            hn = mini_cuda_ops.rms_norm(h, l["in_norm"], self.rms_eps) if self.use_w4 else self._eager_rms_norm(h, l["in_norm"])
            q = l["q"].forward(hn).view(1, self.num_q_heads, self.head_dim)
            k = l["k"].forward(hn).view(1, self.num_kv_heads, self.head_dim)
            v = l["v"].forward(hn).view(1, self.num_kv_heads, self.head_dim)
            if self.use_w4:
                q, k = mini_cuda_ops.fused_rope(q, k, self.cos_cache, self.sin_cache, pos_gpu)
            else:
                q, k = self._eager_rope(q, k, pos_gpu)

            if self.use_paged:
                mini_cuda_ops.paged_kv_cache_update(k, v, self.k_pools[i], self.v_pools[i], self.block_table, pos_gpu)
                attn = mini_cuda_ops.paged_decode_attn(
                    q, self.k_pools[i], self.v_pools[i], self.block_table, self.g_ctx_len,
                    num_splits=self.paged_num_splits,
                )
                attn_out = attn.view(1, self.hidden)
            else:
                mini_cuda_ops.kv_cache_update(
                    k, v, self.k_caches[i], self.v_caches[i],
                    self.attn_mask[0, 0, 0] if i == 0 else None,
                    pos_gpu,
                )
                rep = self.num_q_heads // self.num_kv_heads
                qh = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, 1, D]
                kh = self.k_caches[i].repeat_interleave(rep, dim=1)
                vh = self.v_caches[i].repeat_interleave(rep, dim=1)
                attn = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=self.attn_mask)
                attn_out = attn.squeeze(0).transpose(0, 1).contiguous().view(1, self.hidden)
            o = l["o"].forward(attn_out)

            if self.use_w4:
                hn2, res2 = mini_cuda_ops.fused_add_rms_norm(o, res, l["post_norm"], self.rms_eps)
                g = l["gate"].forward(hn2)
                u = l["up"].forward(hn2)
                act = mini_cuda_ops.fused_swiglu(g, u)
                h = l["down"].forward(act) + res2
            else:
                res2 = o + res
                hn2 = self._eager_rms_norm(res2, l["post_norm"])
                act = F.silu(l["gate"].forward(hn2).float()).mul(l["up"].forward(hn2).float()).to(torch.float16)
                h = l["down"].forward(act) + res2

        h = mini_cuda_ops.rms_norm(h, self.final_norm, self.rms_eps) if self.use_w4 else self._eager_rms_norm(h, self.final_norm)
        return self.lm_head.forward(h)  # [1, vocab]

    def _ensure_decode_graph(self) -> None:
        if self.decode_graph is not None:
            return
        self.g_token.zero_()
        self.g_pos.zero_()
        if self.use_paged:
            self.g_ctx_len.fill_(1)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._decode_step_impl(self.g_token, self.g_pos)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.g_logits = self._decode_step_impl(self.g_token, self.g_pos)
        self.decode_graph = g
        self.reset_kv()

    @torch.inference_mode()
    def eval_ppl(self, token_ids: List[int]) -> float:
        ids = torch.tensor(token_ids, device="cuda", dtype=torch.int64)
        logits = self._forward_prefill(ids[:-1]).float()
        targets = ids[1:]
        loss = F.cross_entropy(logits, targets, reduction="mean").item()
        return math.exp(loss)

    @torch.inference_mode()
    def generate_greedy(self, prompt_ids: List[int], max_new_tokens: int = 64):
        if not prompt_ids:
            raise ValueError("prompt_ids must contain at least one token")
        if max_new_tokens <= 0:
            return [], 0.0, 0.0
        if len(prompt_ids) + max_new_tokens > self.max_seq_len:
            raise ValueError(
                f"total length {len(prompt_ids) + max_new_tokens} exceeds max_seq_len={self.max_seq_len}"
            )
        if self.use_graph:
            self._ensure_decode_graph()
        ids = torch.tensor(prompt_ids, device="cuda", dtype=torch.int64)
        logits = self._forward_prefill(ids, last_token_only=True)
        next_tok = logits[-1].argmax()
        if max_new_tokens == 1:
            return [int(next_tok.item())], 0.0, 0.0

        gen_ids_gpu = torch.empty(max_new_tokens, device="cuda", dtype=torch.int64)
        gen_ids_gpu[0].copy_(next_tok)
        self.g_token.copy_(next_tok.view(1))
        self.g_pos.fill_(len(prompt_ids))
        if self.use_paged:
            self.g_ctx_len.fill_(len(prompt_ids) + 1)

        torch.cuda.synchronize()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()

        for step in range(1, max_new_tokens):
            if self.use_graph:
                self.decode_graph.replay()
                step_logits = self.g_logits
            else:
                step_logits = self._decode_step_impl(self.g_token, self.g_pos)
            next_tok = step_logits[0].argmax()
            gen_ids_gpu[step].copy_(next_tok)
            self.g_token.copy_(next_tok.view(1))
            self.g_pos.add_(1)
            if self.use_paged:
                self.g_ctx_len.add_(1)

        ev_end.record()
        ev_end.synchronize()
        decode_ms = ev_start.elapsed_time(ev_end)
        generated = gen_ids_gpu.cpu().tolist()
        tok_s = (max_new_tokens - 1) / (decode_ms * 1e-3)
        return generated, tok_s, decode_ms
