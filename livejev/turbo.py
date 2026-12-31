"""LiveJev Turbo Streaming Engines (Zero-Retraining GPU & Apple Silicon Acceleration).

Provides two drop-in accelerated streaming runtimes on top of `UnifiedLiveJev`:

1. `TurboStreamingLiveJev` (CUDA GPU / PyTorch eager & CUDA-Graph engine):
   - Fused QKV (`q,k,v`) & Fused GateUp (`gate,up`) frozen Qwen3 projections (168 -> 96 linear launches/event).
   - Fused shared-input Q/V pre-folded TaskMoE-LoRA (48 -> 24 Q/V input bmms) + Zero-Copy GQA SDPA.
   - Dual Static CUDA Graphs for both the 24-layer Event Path and the Per-Frame Head (precomputed
     question-invariant tensors, ATen `gru_cell`, single fused D2H transfer or zero-copy GPU return).
   - Optional post-load weight-only quantization (`quantize="none" | "int8wo" | "int4wo" | "fp8"` via
     `torchao`) applied strictly to the 96 frozen fused Qwen3 projections while keeping all trained
     LoRA adapters, `bridge`, `event_gate`, `ProsodyBranch`, `AnswerHead`, and `READY/DEFER` in high precision.

2. `EdgeTurboStreamingLiveJev` (Apple Silicon & CPU edge acceleration):
   - `FastHeadRunner`: exact fp32 algebraic head runner matching the 24.71M Dual-Path ProsodyBranch
     (precomputed call-constant projections, fused frame-level matvecs, cached `lm_proj(held_h)`).
   - `FusedQwen3EventRunner`: fused PyTorch CPU (`cpu_fused_fp32`, `cpu_fused_fp16`, `cpu_fused_bf16`,
     `cpu_qnnpack_int8`) and Apple MPS (`mps_fused_fp32`, `mps_fused_fp16`, `mps_fused_bf16`) runner.
   - `MlxQwen3EventRunner`: Apple Silicon Metal GPU runner via MLX (`mlx_fp16`, `mlx_q8`, `mlx_q4`,
     plus CPU MLX variants) keeping trained LoRA in `fp16` and head/prosody in `fp32`.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import (
    MAX_SCORE_K,
    StaticRingKVCache,
    TaskMoELoRALinear,
    UnifiedLiveJev,
    coral_level_probs,
    format_question_prefix,
    prepare_questions,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h_kv, seq_len, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, seq_len, d).reshape(b, h_kv * n_rep, seq_len, d)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (weight.shape[0],), weight, eps)


def _apply_rope(q: torch.Tensor, k: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    half = q.shape[-1] // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return q * cos + q_rot * sin, k * cos + k_rot * sin


@torch.no_grad()
def _pack_lora_fast(
    lora_mod: TaskMoELoRALinear,
    w_route: torch.Tensor,
    top_k: int,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-pack active top-k TaskMoE-LoRA experts into contiguous bmm tensors in `dtype`."""
    R = w_route.shape[0]
    k = min(int(top_k), lora_mod.n_experts)
    vals, idx = torch.topk(w_route.float(), k, dim=-1)  # [R, k]
    A_sel = lora_mod.A.detach().float()[idx.to(lora_mod.A.device)]  # [R, k, r, din]
    A_T = A_sel.reshape(R, k * lora_mod.rank, -1).transpose(1, 2).contiguous()
    B_sel = lora_mod.B.detach().float()[idx.to(lora_mod.B.device)] * (
        vals.to(lora_mod.B.device)[:, :, None, None] * lora_mod.scale
    )
    B_T = B_sel.permute(0, 1, 3, 2).reshape(R, k * lora_mod.rank, -1).contiguous()
    if device is not None:
        return A_T.to(device=device, dtype=dtype), B_T.to(device=device, dtype=dtype)
    return A_T.to(dtype), B_T.to(dtype)


def _coral_level_probs_np(q: np.ndarray) -> np.ndarray:
    """Exact float32 NumPy mirror of `coral_level_probs` for single-transfer CPU slicing."""
    q = np.clip(q.astype(np.float32, copy=False), 0.0, 1.0)
    p0 = 1.0 - q[:1]
    if q.shape[-1] > 1:
        mid = np.maximum(q[:-1] - q[1:], 0.0)
        p = np.concatenate([p0, mid, q[-1:]], axis=-1)
    else:
        p = np.concatenate([p0, q[-1:]], axis=-1)
    denom = max(float(p.sum()), 1e-8)
    return (p / denom).astype(np.float32, copy=False)


class _ManualInt8WeightOnlyLinear(nn.Module):
    """Fallback per-channel symmetric int8 weight-only linear when torchao is unavailable on CPU."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        w = lin.weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q_w = torch.round(w / scale).clamp(-127, 127).to(torch.int8).contiguous()
        self.register_buffer("q_weight", q_w)
        self.register_buffer("scale", scale.to(lin.weight.dtype).contiguous())
        if lin.bias is not None:
            self.register_buffer("bias", lin.bias.detach().clone().contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_weight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _cuda_sm_version(device: torch.device) -> Tuple[int, int]:
    if device.type != "cuda":
        return (0, 0)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(idx)


def apply_weight_only_quant(
    layers_module: nn.ModuleList,
    quantize: str,
    device: torch.device,
) -> Tuple[str, int]:
    """Quantize ONLY the frozen fused Qwen3 `nn.Linear` projections inside `layers_module`.

    Supported modes:
      - "none":   keep original lm_dtype (no quantization)
      - "int8wo": int8 weight-only (torchao Int8WeightOnlyConfig / int8_weight_only, or CPU fallback)
      - "int4wo": int4 weight-only (torchao Int4WeightOnlyConfig / int4_weight_only)
      - "fp8":    float8 weight-only (torchao Float8WeightOnlyConfig / float8_weight_only, SM >= 8.9)
    """
    qmode = str(quantize).lower().strip()
    if qmode in ("none", "", "bf16", "fp16", "fp32"):
        return "none", 0
    if qmode not in ("int8wo", "int4wo", "fp8"):
        raise ValueError(f"Unsupported quantize mode: {quantize!r}. Expected 'none', 'int8wo', 'int4wo', or 'fp8'.")

    target_names = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")

    def _is_target_linear(mod: nn.Module, fqn: str = "") -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        leaf = fqn.rsplit(".", 1)[-1] if fqn else ""
        return (not leaf) or (leaf in target_names)

    n_targets = sum(1 for name, mod in layers_module.named_modules() if _is_target_linear(mod, name))

    if qmode == "fp8" and device.type == "cuda":
        sm = _cuda_sm_version(device)
        if sm < (8, 9):
            raise RuntimeError(f"quantize='fp8' requires CUDA SM >= 8.9 (Ada/Hopper+), found SM {sm[0]}.{sm[1]}.")

    torchao_err: Optional[Exception] = None
    try:
        import torchao.quantization as taoq  # type: ignore

        quantize_fn = getattr(taoq, "quantize_", None)
        if quantize_fn is None:
            raise ImportError("torchao.quantization.quantize_ not found")

        cfg = None
        api_name = ""
        if qmode == "int8wo":
            if hasattr(taoq, "Int8WeightOnlyConfig"):
                cfg = taoq.Int8WeightOnlyConfig()
                api_name = "torchao.Int8WeightOnlyConfig"
            elif hasattr(taoq, "int8_weight_only"):
                cfg = taoq.int8_weight_only()
                api_name = "torchao.int8_weight_only"
        elif qmode == "int4wo":
            min_in = min(
                mod.in_features for name, mod in layers_module.named_modules() if _is_target_linear(mod, name)
            )
            group_size = 128 if (min_in % 128 == 0) else (64 if (min_in % 64 == 0) else 32)
            if hasattr(taoq, "Int4WeightOnlyConfig"):
                try:
                    cfg = taoq.Int4WeightOnlyConfig(group_size=group_size)
                except TypeError:
                    cfg = taoq.Int4WeightOnlyConfig()
                api_name = f"torchao.Int4WeightOnlyConfig(g={group_size})"
            elif hasattr(taoq, "int4_weight_only"):
                cfg = taoq.int4_weight_only(group_size=group_size)
                api_name = f"torchao.int4_weight_only(g={group_size})"
        elif qmode == "fp8":
            if hasattr(taoq, "Float8WeightOnlyConfig"):
                cfg = taoq.Float8WeightOnlyConfig()
                api_name = "torchao.Float8WeightOnlyConfig"
            elif hasattr(taoq, "float8_weight_only"):
                cfg = taoq.float8_weight_only()
                api_name = "torchao.float8_weight_only"

        if cfg is None:
            raise ImportError(f"torchao does not expose a config/factory for {qmode!r}")

        quantize_fn(layers_module, cfg, filter_fn=_is_target_linear)
        return api_name, n_targets
    except Exception as exc:
        torchao_err = exc

    if qmode == "int8wo" and device.type == "cpu":
        for layer in layers_module:
            for attr in target_names:
                lin = getattr(layer, attr, None)
                if isinstance(lin, nn.Linear):
                    setattr(layer, attr, _ManualInt8WeightOnlyLinear(lin).to(device))
        return "manual_int8wo_cpu_fallback", n_targets

    raise RuntimeError(
        f"quantize={qmode!r} requires `torchao` on {device} (install via `pip install torchao`). "
        f"Original error: {torchao_err}"
    )


# ---------------------------------------------------------------------------
# 1. GPU / PyTorch Turbo Engine (Fused QKV/GateUp + Fused Q/V LoRA + Dual CUDA Graphs)
# ---------------------------------------------------------------------------

class TurboQwenLayer(nn.Module):
    """Fused Qwen3 Decoder Layer for Zero-Overhead Streaming Event Inference."""

    def __init__(
        self,
        src_layer: nn.Module,
        w_route: torch.Tensor,
        top_k: int,
        lm_dtype: torch.dtype,
        device: torch.device,
        clone_unfused_weights: bool = False,
    ):
        super().__init__()
        attn = src_layer.self_attn
        mlp = src_layer.mlp

        self.head_dim = int(attn.head_dim)
        self.num_kv_groups = int(attn.num_key_value_groups)
        self.scaling = float(attn.scaling)

        def _unwrap(mod):
            if isinstance(mod, TaskMoELoRALinear):
                return mod.base, mod
            return mod, None

        q_base, q_lora = _unwrap(attn.q_proj)
        k_base, k_lora = _unwrap(attn.k_proj)
        v_base, v_lora = _unwrap(attn.v_proj)
        o_base, o_lora = _unwrap(attn.o_proj)

        self.hidden_size = int(q_base.in_features)
        self.q_dim = int(q_base.out_features)
        self.k_dim = int(k_base.out_features)
        self.v_dim = int(v_base.out_features)
        self.num_heads = self.q_dim // self.head_dim
        self.num_kv_heads = self.k_dim // self.head_dim
        self.inter_dim = int(mlp.gate_proj.out_features)

        self.input_layernorm = src_layer.input_layernorm
        self.post_attention_layernorm = src_layer.post_attention_layernorm
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.act_fn = mlp.act_fn

        has_qkv_bias = any(m.bias is not None for m in (q_base, k_base, v_base))
        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_dim + self.k_dim + self.v_dim, bias=has_qkv_bias, device=device, dtype=lm_dtype
        )
        with torch.no_grad():
            w_qkv = torch.cat(
                [q_base.weight.data.to(device=device, dtype=lm_dtype),
                 k_base.weight.data.to(device=device, dtype=lm_dtype),
                 v_base.weight.data.to(device=device, dtype=lm_dtype)],
                dim=0,
            ).contiguous()
            self.qkv_proj.weight.copy_(w_qkv)
            if has_qkv_bias:
                b_parts = [
                    m.bias.data.to(device=device, dtype=lm_dtype)
                    if m.bias is not None
                    else torch.zeros(m.out_features, device=device, dtype=lm_dtype)
                    for m in (q_base, k_base, v_base)
                ]
                self.qkv_proj.bias.copy_(torch.cat(b_parts, dim=0).contiguous())
        self.qkv_proj.requires_grad_(False)

        self.o_proj = self._wrap_linear(o_base, device, lm_dtype, clone_weights=clone_unfused_weights)

        has_gu_bias = (mlp.gate_proj.bias is not None) or (mlp.up_proj.bias is not None)
        self.gate_up_proj = nn.Linear(
            self.hidden_size, 2 * self.inter_dim, bias=has_gu_bias, device=device, dtype=lm_dtype
        )
        with torch.no_grad():
            w_gu = torch.cat(
                [mlp.gate_proj.weight.data.to(device=device, dtype=lm_dtype),
                 mlp.up_proj.weight.data.to(device=device, dtype=lm_dtype)],
                dim=0,
            ).contiguous()
            self.gate_up_proj.weight.copy_(w_gu)
            if has_gu_bias:
                b_parts = [
                    m.bias.data.to(device=device, dtype=lm_dtype)
                    if m.bias is not None
                    else torch.zeros(m.out_features, device=device, dtype=lm_dtype)
                    for m in (mlp.gate_proj, mlp.up_proj)
                ]
                self.gate_up_proj.bias.copy_(torch.cat(b_parts, dim=0).contiguous())
        self.gate_up_proj.requires_grad_(False)

        self.down_proj = self._wrap_linear(mlp.down_proj, device, lm_dtype, clone_weights=clone_unfused_weights)

        self.has_fused_qv_lora = (q_lora is not None) and (v_lora is not None)
        self.has_q_lora = q_lora is not None
        self.has_k_lora = k_lora is not None
        self.has_v_lora = v_lora is not None
        self.has_o_lora = o_lora is not None
        self.kr_q = 0
        self.kr_v = 0

        if self.has_fused_qv_lora:
            Aq_T, Bq_T = _pack_lora_fast(q_lora, w_route, top_k, lm_dtype, device=device)
            Av_T, Bv_T = _pack_lora_fast(v_lora, w_route, top_k, lm_dtype, device=device)
            self.kr_q = int(Aq_T.shape[-1])
            self.kr_v = int(Av_T.shape[-1])
            self.register_buffer("A_qv_T", torch.cat([Aq_T, Av_T], dim=-1).contiguous())
            self.register_buffer("B_q_T", Bq_T)
            self.register_buffer("B_v_T", Bv_T)
        else:
            if q_lora is not None:
                Aq_T, Bq_T = _pack_lora_fast(q_lora, w_route, top_k, lm_dtype, device=device)
                self.register_buffer("A_q_T", Aq_T)
                self.register_buffer("B_q_T", Bq_T)
            if v_lora is not None:
                Av_T, Bv_T = _pack_lora_fast(v_lora, w_route, top_k, lm_dtype, device=device)
                self.register_buffer("A_v_T", Av_T)
                self.register_buffer("B_v_T", Bv_T)

        if k_lora is not None:
            Ak_T, Bk_T = _pack_lora_fast(k_lora, w_route, top_k, lm_dtype, device=device)
            self.register_buffer("A_k_T", Ak_T)
            self.register_buffer("B_k_T", Bk_T)

        if o_lora is not None:
            Ao_T, Bo_T = _pack_lora_fast(o_lora, w_route, top_k, lm_dtype, device=device)
            self.register_buffer("A_o_T", Ao_T)
            self.register_buffer("B_o_T", Bo_T)

    @staticmethod
    def _wrap_linear(src: nn.Linear, device: torch.device, dtype: torch.dtype, clone_weights: bool) -> nn.Linear:
        if (not clone_weights) and (src.weight.device == device) and (src.weight.dtype == dtype):
            lin = nn.Linear(src.in_features, src.out_features, bias=(src.bias is not None), device="meta")
            lin.weight = src.weight
            lin.bias = src.bias
            return lin
        lin = nn.Linear(src.in_features, src.out_features, bias=(src.bias is not None), device=device, dtype=dtype)
        with torch.no_grad():
            lin.weight.copy_(src.weight.data.to(device=device, dtype=dtype))
            if src.bias is not None:
                lin.bias.copy_(src.bias.data.to(device=device, dtype=dtype))
        lin.requires_grad_(False)
        return lin

    def _qkv_with_lora(self, h_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = self.qkv_proj(h_norm)
        q, k, v = qkv.split((self.q_dim, self.k_dim, self.v_dim), dim=-1)
        if self.has_fused_qv_lora:
            h_qv = torch.bmm(h_norm, self.A_qv_T)
            h_q, h_v = h_qv.split((self.kr_q, self.kr_v), dim=-1)
            q = q + torch.bmm(h_q, self.B_q_T)
            v = v + torch.bmm(h_v, self.B_v_T)
        else:
            if self.has_q_lora:
                q = q + torch.bmm(torch.bmm(h_norm, self.A_q_T), self.B_q_T)
            if self.has_v_lora:
                v = v + torch.bmm(torch.bmm(h_norm, self.A_v_T), self.B_v_T)
        if self.has_k_lora:
            k = k + torch.bmm(torch.bmm(h_norm, self.A_k_T), self.B_k_T)
        return q, k, v

    def _o_with_lora(self, attn_out: torch.Tensor) -> torch.Tensor:
        out = self.o_proj(attn_out)
        if self.has_o_lora:
            out = out + torch.bmm(torch.bmm(attn_out, self.A_o_T), self.B_o_T)
        return out

    def _mlp_fused(self, h: torch.Tensor) -> torch.Tensor:
        gu = self.gate_up_proj(h)
        gate, up = gu.split((self.inter_dim, self.inter_dim), dim=-1)
        return self.down_proj(self.act_fn(gate) * up)

    def forward_prefill(
        self,
        h: torch.Tensor,
        cos_u: torch.Tensor,
        sin_u: torch.Tensor,
        attn_mask: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        lq_max: int,
    ) -> torch.Tensor:
        R, L, _ = h.shape
        residual = h
        h_norm = self.input_layernorm(h)

        q, k, v = self._qkv_with_lora(h_norm)
        q = self.q_norm(q.view(R, L, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(R, L, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(R, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = (q * cos_u) + (_rotate_half(q) * sin_u)
        k = (k * cos_u) + (_rotate_half(k) * sin_u)

        k_buf[:, :, :lq_max, :].copy_(k)
        v_buf[:, :, :lq_max, :].copy_(v)

        k_rep = _repeat_kv(k, self.num_kv_groups)
        v_rep = _repeat_kv(v, self.num_kv_groups)
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
        )
        attn_out = attn_out.transpose(1, 2).reshape(R, L, self.q_dim).contiguous()
        h = residual + self._o_with_lora(attn_out)

        residual = h
        h = residual + self._mlp_fused(self.post_attention_layernorm(h))
        return h

    def forward_decode(
        self,
        h: torch.Tensor,
        cos_u: torch.Tensor,
        sin_u: torch.Tensor,
        attn_mask: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        slot_idx: torch.Tensor,
    ) -> torch.Tensor:
        R = h.shape[0]
        residual = h
        h_norm = self.input_layernorm(h)

        q, k, v = self._qkv_with_lora(h_norm)
        q = self.q_norm(q.view(R, 1, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(R, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(R, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = (q * cos_u) + (_rotate_half(q) * sin_u)
        k = (k * cos_u) + (_rotate_half(k) * sin_u)

        k_buf.index_copy_(2, slot_idx, k)
        v_buf.index_copy_(2, slot_idx, v)

        if self.num_kv_groups > 1:
            q_gqa = q.view(R, self.num_kv_heads, self.num_kv_groups, self.head_dim)
            attn_out = F.scaled_dot_product_attention(
                q_gqa, k_buf, v_buf, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
            )
            attn_out = attn_out.reshape(R, 1, self.q_dim)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k_buf, v_buf, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
            )
            attn_out = attn_out.reshape(R, 1, self.q_dim)

        h = residual + self._o_with_lora(attn_out)

        residual = h
        h = residual + self._mlp_fused(self.post_attention_layernorm(h))
        return h


class _TurboEventModule(nn.Module):
    """Static-shape 1-token Event Path: Bridge + RoPE + 24 Fused TurboQwenLayers + out_norm."""

    def __init__(
        self,
        bridge: nn.Module,
        rotary_emb: nn.Module,
        turbo_layers: nn.ModuleList,
        out_norm: nn.Module,
        ring_cache: StaticRingKVCache,
        R: int,
        lm_dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.bridge = bridge
        self.rotary_emb = rotary_emb
        self.turbo_layers = turbo_layers
        self.out_norm = out_norm
        self.ring_cache = ring_cache
        self.R = int(R)
        self.lm_dtype = lm_dtype
        self._fast_rope = hasattr(rotary_emb, "inv_freq") and (getattr(rotary_emb, "rope_type", "default") == "default")
        if self._fast_rope:
            self.register_buffer("_inv_freq", rotary_emb.inv_freq.detach().float().to(device).view(1, 1, -1))
            self._attn_scaling = float(getattr(rotary_emb, "attention_scaling", 1.0))

    def forward(self, emit_vec_buf: torch.Tensor, pos_buf: torch.Tensor, static_mask: torch.Tensor) -> torch.Tensor:
        e_l04 = self.bridge(emit_vec_buf).to(self.lm_dtype)  # [1, 1024]
        h = e_l04.unsqueeze(0).expand(self.R, 1, -1).contiguous()
        if self._fast_rope:
            freqs = pos_buf.float().unsqueeze(-1) * self._inv_freq  # [R, 1, head_dim // 2]
            emb = torch.cat((freqs, freqs), dim=-1)                 # [R, 1, head_dim]
            if self._attn_scaling != 1.0:
                cos_u = (emb.cos() * self._attn_scaling).to(self.lm_dtype).unsqueeze(1)
                sin_u = (emb.sin() * self._attn_scaling).to(self.lm_dtype).unsqueeze(1)
            else:
                cos_u = emb.cos().to(self.lm_dtype).unsqueeze(1)
                sin_u = emb.sin().to(self.lm_dtype).unsqueeze(1)
        else:
            cos, sin = self.rotary_emb(h, pos_buf)
            cos_u = cos.unsqueeze(1)
            sin_u = sin.unsqueeze(1)
        slot_idx = self.ring_cache.slot_idx
        k_bufs = self.ring_cache.k_bufs
        v_bufs = self.ring_cache.v_bufs
        for li, layer in enumerate(self.turbo_layers):
            h = layer.forward_decode(h, cos_u, sin_u, static_mask, k_bufs[li], v_bufs[li], slot_idx)
        return self.out_norm(h)[:, 0, :].float()


class TurboStreamingLiveJev:
    """GPU Latency Turbo Streaming Engine for LiveJev (Drop-In Superset of StreamingUnifiedLiveJev).

    Combines:
      1. Fused QKV + Fused GateUp frozen Qwen3 projections (168 -> 96 linear launches/event)
      2. Fused shared-input Q/V pre-folded LoRA (48 -> 24 Q/V input bmms) + zero-copy GQA SDPA
      3. Dual Static CUDA Graphs: dedicated graph for Event Path AND dedicated graph for Per-Frame Head
      4. Optional weight-only quantization (`none | int8wo | int4wo | fp8`) of ONLY the 96 frozen Qwen3
         projections while keeping all LoRA, bridge, gate, ProsodyBranch, AnswerHead, and READY/DEFER
         in high precision.
    """

    def __init__(
        self,
        model: UnifiedLiveJev,
        q_prefixes: List[torch.Tensor],
        qe: torch.Tensor,
        oe: torch.Tensor,
        om: torch.Tensor,
        device: torch.device,
        is_yn: Optional[torch.Tensor] = None,
        is_score: Optional[torch.Tensor] = None,
        Ks: Optional[List[int]] = None,
        quantize: str = "none",
        use_cuda_graph: bool = True,
        event_mode: str = "auto",
        use_early: Optional[bool] = None,
    ):
        self.model = model
        self.device = torch.device(device)
        self.R = len(q_prefixes)
        self.Lqs = [int(p.shape[0]) for p in q_prefixes]
        self.Lq_max = max(self.Lqs)
        self.qe = qe.to(self.device)
        self.oe = oe.to(self.device)
        self.om = om.to(self.device)
        self.K = int(self.oe.shape[1])
        self.is_yn = is_yn.to(self.device) if is_yn is not None else None
        self.is_score = (
            is_score.to(self.device)
            if is_score is not None
            else torch.zeros(self.R, dtype=torch.bool, device=self.device)
        )
        self.is_score_cpu = [bool(self.is_score[i].item()) for i in range(self.R)]
        self.Ks = [int(k) for k in Ks] if Ks is not None else [int(self.om[i].sum().item()) for i in range(self.R)]
        self.q_prefixes = [p.to(self.device) for p in q_prefixes]
        self.lm_dtype = model.qwen.embed_tokens.weight.dtype
        self.quantize = str(quantize).lower().strip()
        self.use_cuda_graph = bool(use_cuda_graph) and (self.device.type == "cuda")
        self.event_mode = str(event_mode).lower().strip()
        self.use_early = use_early

        self._pos_base = torch.tensor([[lq] for lq in self.Lqs], device=self.device, dtype=torch.long)
        self._event_graph: Optional[torch.cuda.CUDAGraph] = None
        self._compiled_event_module = None
        self._gate_graph: Optional[torch.cuda.CUDAGraph] = None
        self._head_graph_early: Optional[torch.cuda.CUDAGraph] = None
        self._head_graph_no_early: Optional[torch.cuda.CUDAGraph] = None
        self.event_exec_mode = "eager"
        self.head_exec_mode = "eager"
        self.quant_backend = "none"
        self.quantized_linear_count = 0

        self._build_turbo_engine()

    @classmethod
    def from_questions(
        cls,
        model: UnifiedLiveJev,
        tok,
        questions: Sequence[Union[str, Dict]],
        device: Optional[Union[str, torch.device]] = None,
        quantize: str = "none",
        use_cuda_graph: bool = True,
        event_mode: str = "auto",
        use_early: Optional[bool] = None,
    ) -> "TurboStreamingLiveJev":
        """Build a Turbo CUDA streaming session from yes_no, choice, and/or score question specs.

        Automatically applies Option-Aware Choice prefixes (`format_question_prefix`) to every `choice` question.
        """
        dev = torch.device(device) if device is not None else next(model.bridge.parameters()).device
        prep = prepare_questions(model, tok, questions, device=dev)
        return cls(
            model,
            prep["q_prefixes"],
            prep["qe"],
            prep["oe"],
            prep["om"],
            dev,
            is_yn=prep["is_yn"],
            is_score=prep["is_score"],
            Ks=prep["Ks"],
            quantize=quantize,
            use_cuda_graph=use_cuda_graph,
            event_mode=event_mode,
            use_early=use_early,
        )

    @torch.no_grad()
    def _build_turbo_engine(self):
        m = self.model
        n_act = m.end_layer - m.start_layer
        self.n_active_layers = n_act

        self.w_route, _ = m.route_questions(self.qe)

        clone_unfused = self.quantize not in ("none", "", "bf16", "fp16", "fp32")
        layers = [
            TurboQwenLayer(
                m.qwen.layers[m.start_layer + li],
                self.w_route,
                m.top_k,
                self.lm_dtype,
                self.device,
                clone_unfused_weights=clone_unfused,
            )
            for li in range(n_act)
        ]
        self.turbo_layers = nn.ModuleList(layers).eval()

        self.quant_backend, self.quantized_linear_count = apply_weight_only_quant(
            self.turbo_layers, self.quantize, self.device
        )

        H_kv = self.turbo_layers[0].num_kv_heads
        D_h = self.turbo_layers[0].head_dim
        tot_len = self.Lq_max + m.w_ev
        k_bufs = [
            torch.zeros(self.R, H_kv, tot_len, D_h, device=self.device, dtype=self.lm_dtype)
            for _ in range(n_act)
        ]
        v_bufs = [
            torch.zeros(self.R, H_kv, tot_len, D_h, device=self.device, dtype=self.lm_dtype)
            for _ in range(n_act)
        ]
        self.ring_cache = StaticRingKVCache(k_bufs, v_bufs, self.Lq_max, m.w_ev)

        self.prefix_valid = torch.zeros(self.R, self.Lq_max, dtype=torch.bool, device=self.device)
        h = torch.zeros(self.R, self.Lq_max, 1024, device=self.device, dtype=self.lm_dtype)
        pos_ids = torch.zeros(self.R, self.Lq_max, device=self.device, dtype=torch.long)
        cmask = torch.full((self.R, 1, self.Lq_max, self.Lq_max), float("-inf"), device=self.device, dtype=self.lm_dtype)
        for i, (qp, Lq) in enumerate(zip(self.q_prefixes, self.Lqs)):
            pad = self.Lq_max - Lq
            h[i, pad:] = qp.to(self.lm_dtype)
            pos_ids[i, pad:] = torch.arange(Lq, device=self.device)
            self.prefix_valid[i, pad:] = True
            idx = torch.arange(Lq, device=self.device)
            tri = idx[None, :] <= idx[:, None]
            cmask[i, 0, pad:, pad:] = torch.where(
                tri,
                torch.zeros((), device=self.device, dtype=self.lm_dtype),
                torch.full((), float("-inf"), device=self.device, dtype=self.lm_dtype),
            )
            for p_idx in range(pad):
                cmask[i, 0, p_idx, p_idx] = 0.0

        cos, sin = m.qwen.rotary_emb(h, pos_ids)
        cos_u, sin_u = cos.unsqueeze(1), sin.unsqueeze(1)
        for li, layer in enumerate(self.turbo_layers):
            h = layer.forward_prefill(h, cos_u, sin_u, cmask, k_bufs[li], v_bufs[li], self.Lq_max)
        self._init_held_h = m.out_norm(h)[:, -1:, :].float().contiguous().clone()

        self.emit_vec_buf = torch.zeros((1, 8192), device=self.device, dtype=torch.float32)
        self._cal_sum_buf = torch.zeros((8192,), device=self.device, dtype=torch.float32)
        self._static_mask = torch.full((self.R, 1, 1, tot_len), float("-inf"), device=self.device, dtype=self.lm_dtype)
        self._static_mask[:, :, :, :self.Lq_max] = torch.where(
            self.prefix_valid[:, None, None, :],
            torch.zeros((), device=self.device, dtype=self.lm_dtype),
            torch.full((), float("-inf"), device=self.device, dtype=self.lm_dtype),
        )
        self._pos_buf = self._pos_base.clone()

        self._event_module = _TurboEventModule(
            bridge=m.bridge,
            rotary_emb=m.qwen.rotary_emb,
            turbo_layers=self.turbo_layers,
            out_norm=m.out_norm,
            ring_cache=self.ring_cache,
            R=self.R,
            lm_dtype=self.lm_dtype,
            device=self.device,
        ).eval()

        self._precompute_head_constants()

        head = m.head
        d_model = int(head.gru.hidden_size)
        pros_dim = int(head.pros_dim)
        self._head_d_model = d_model
        self._head_pros_dim = pros_dim

        self.x_live_buf = torch.zeros((1, 1, 8192), device=self.device, dtype=torch.float32)
        self.x_early_buf = torch.zeros((1, 1, head.pros_early_dim), device=self.device, dtype=torch.float32)
        self.held_h_buf = self._init_held_h.clone()
        self.p_gate_buf = torch.zeros((1, 1, 2), device=self.device, dtype=torch.float32)
        self.gru_buf = torch.zeros((1, self.R, d_model), device=self.device, dtype=torch.float32)
        self.pros_gru_buf = torch.zeros((1, 1, pros_dim), device=self.device, dtype=torch.float32)
        self.pros_sum_buf = torch.zeros((1, pros_dim), device=self.device, dtype=torch.float32)
        self.pros_w_buf = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        self.pros_max_buf = torch.zeros((1, pros_dim), device=self.device, dtype=torch.float32)
        self.pros_has_max_buf = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        self._ones_hm = torch.ones((1, 1), device=self.device, dtype=torch.float32)

        n_cuts = MAX_SCORE_K - 1
        self.p_yes_buf = torch.zeros((self.R,), device=self.device, dtype=torch.float32)
        self.p_ready_buf = torch.zeros((self.R,), device=self.device, dtype=torch.float32)
        self.score_buf = torch.zeros((self.R, n_cuts), device=self.device, dtype=torch.float32)
        self.ans_probs_buf = torch.zeros((self.R, self.K), device=self.device, dtype=torch.float32)
        self.score_sig_buf = torch.zeros((self.R, n_cuts), device=self.device, dtype=torch.float32)
        self.packed_fast_buf = torch.zeros((2, self.R), device=self.device, dtype=torch.float32)
        self.packed_full_buf = torch.zeros((self.R, 1 + self.K + n_cuts), device=self.device, dtype=torch.float32)

        self._setup_cuda_graphs()
        self.reset()

    @torch.no_grad()
    def _precompute_head_constants(self):
        head = self.model.head
        qf = self.qe.float()

        v_raw = self.oe[..., 1024:].float() + head.opt_fc2(F.gelu(head.opt_fc1(self.oe.float())))
        self._v_opt = F.normalize(v_raw, dim=-1).contiguous()
        self._logit_scale_val = head.logit_scale.exp().clamp(max=50.0).detach().clone()

        gp, bp = head.pros_film(qf).chunk(2, dim=-1)
        self._gp1 = (1.0 + gp).contiguous()
        self._bp = bp.contiguous()
        self._g_pros = torch.sigmoid(head.pros_q_gate(qf)).contiguous()
        self._g_yn = torch.sigmoid(head.pros_yn_gate(qf)).contiguous()
        self._g_sc = torch.sigmoid(head.pros_sc_gate(qf)).contiguous()

        gi, bi = head.ready_film_in(qf).chunk(2, dim=-1)
        self._gi1 = (1.0 + gi).contiguous()
        self._bi = bi.contiguous()
        go, bo = head.ready_film_out(qf).chunk(2, dim=-1)
        self._go1 = (1.0 + go).contiguous()
        self._bo = bo.contiguous()
        self._rq = head.ready_q(qf).contiguous()

        raw = head.score_cuts(qf)
        c0 = raw[:, :1]
        deltas = F.softplus(raw[:, 1:]) + 0.05
        self._score_cuts = torch.cat([c0, c0 + torch.cumsum(deltas, dim=-1)], dim=-1).contiguous()

        self._om_inv = (~self.om).contiguous()
        if self.K >= 2:
            if self.is_yn is None:
                self._apply_yn = (self.K == 2)
                self._yn_mask_f = torch.ones((self.R, 1), device=self.device, dtype=torch.float32)
            else:
                yn_b = self.is_yn.to(device=self.device, dtype=torch.bool)
                self._apply_yn = bool(yn_b.any().item())
                self._yn_mask_f = yn_b.float().unsqueeze(-1).contiguous()
        else:
            self._apply_yn = False
            self._yn_mask_f = torch.zeros((self.R, 1), device=self.device, dtype=torch.float32)

        self._use_gru_cell_pros = (head.pros_gru.num_layers == 1) and (not head.pros_gru.bidirectional)
        self._use_gru_cell_ready = (head.gru.num_layers == 1) and (not head.gru.bidirectional)

    def _gate_step_fn(self):
        g_raw = torch.sigmoid(self.model.event_gate(self.x_live_buf[:, 0, :]).float())
        if g_raw.ndim == 1:
            self.p_gate_buf[0, 0, 0].copy_(g_raw[0])
            self.p_gate_buf[0, 0, 1].zero_()
        else:
            self.p_gate_buf[0, 0].copy_(g_raw[0])

    def _event_step_fn(self):
        h_out = self._event_module(self.emit_vec_buf, self._pos_buf, self._static_mask)
        self.held_h_buf[:, 0, :].copy_(h_out)

    def _head_step_fn(self, use_early: bool):
        head = self.model.head
        hf = self.held_h_buf[:, 0, :]
        x_live_2d = self.x_live_buf[:, 0, :]
        pg = self.p_gate_buf[:, 0, :]

        x_l25 = x_live_2d[:, :head.pros_in_dim]
        p_in = head.pros_proj(x_l25)
        if use_early:
            p_in = p_in + head.pros_early_alpha * head.pros_early_proj(self.x_early_buf[:, 0, :])

        if self._use_gru_cell_pros:
            p_gru = torch._VF.gru_cell(
                p_in,
                self.pros_gru_buf[0],
                head.pros_gru.weight_ih_l0,
                head.pros_gru.weight_hh_l0,
                head.pros_gru.bias_ih_l0,
                head.pros_gru.bias_hh_l0,
            )
            self.pros_gru_buf[0].copy_(p_gru)
        else:
            p_gru_3d, new_pg = head.pros_gru(p_in.unsqueeze(1), self.pros_gru_buf)
            p_gru = p_gru_3d[:, 0, :]
            self.pros_gru_buf.copy_(new_pg)

        w0 = pg[:, 1:2].clamp(0.0, 1.0)
        eff_decay = 1.0 - 0.04 * w0
        new_sum = eff_decay * self.pros_sum_buf + w0 * p_in
        new_w = eff_decay * self.pros_w_buf + w0
        p_mean = new_sum / new_w.clamp(min=1e-4)
        active = w0 >= 0.35
        cand_max = torch.where(self.pros_has_max_buf > 0.5, torch.maximum(self.pros_max_buf * 0.985, p_in), p_in)
        new_max = torch.where(active, cand_max, self.pros_max_buf)
        new_has_max = torch.where(active, self._ones_hm, self.pros_has_max_buf)
        self.pros_sum_buf.copy_(new_sum)
        self.pros_w_buf.copy_(new_w)
        self.pros_max_buf.copy_(new_max)
        self.pros_has_max_buf.copy_(new_has_max)

        p_fused = head.pros_fuse(torch.cat([p_gru, p_mean, new_max], dim=-1))
        p_mod = p_fused * self._gp1 + self._bp

        hf_eff = hf + self._g_pros * head.pros_out(p_mod)

        h_norm = head.ans_ln(hf_eff)
        u_raw = hf_eff + head.ans_fc2(F.gelu(head.ans_fc1(h_norm)))
        u = F.normalize(u_raw, dim=-1)
        ans_logits = torch.bmm(self._v_opt, u.unsqueeze(-1)).squeeze(-1) * self._logit_scale_val

        if self._apply_yn:
            dyn = (head.direct_yn(h_norm) + self._g_yn * head.pros_yn(p_mod)) * self._yn_mask_f
            if self.K == 2:
                ans_logits = ans_logits + dyn
            else:
                ans_logits = torch.cat([ans_logits[:, :2] + dyn, ans_logits[:, 2:]], dim=-1)

        ans_logits_masked = ans_logits.masked_fill(self._om_inv, -1e4)
        ans_probs = torch.softmax(ans_logits.masked_fill(self._om_inv, float("-inf")), dim=-1)

        s_sem = head.score_proj(h_norm)
        s_eff = s_sem + self._g_sc * head.pros_sc(p_mod)
        score_cum = s_eff - self._score_cuts

        lm_h = head.lm_proj(hf)
        live_h = head.live_proj(x_live_2d)
        gate_h = head.gate_proj(pg)
        fused = head.fuse_ln(lm_h + live_h + gate_h)
        inp = fused * self._gi1 + self._bi

        if self._use_gru_cell_ready:
            z = torch._VF.gru_cell(
                inp,
                self.gru_buf[0],
                head.gru.weight_ih_l0,
                head.gru.weight_hh_l0,
                head.gru.bias_ih_l0,
                head.gru.bias_hh_l0,
            )
            self.gru_buf[0].copy_(z)
        else:
            z_3d, new_gru = head.gru(inp.unsqueeze(1), self.gru_buf)
            z = z_3d[:, 0, :]
            self.gru_buf.copy_(new_gru)

        z_mod = head.ready_ln(z) * self._go1 + self._bo
        live_mod = (live_h + gate_h) * self._go1
        rh = F.gelu(head.ready_h(z_mod) + self._rq + head.ready_s(live_mod))
        rh = rh + F.gelu(head.ready_h2(rh))
        ready_logits = head.ready_out(rh)

        p_yes = torch.softmax(ans_logits_masked[:, :2], dim=-1)[:, 0]
        p_ready = torch.softmax(ready_logits, dim=-1)[:, 1]
        score_sig = torch.sigmoid(score_cum)

        self.p_yes_buf.copy_(p_yes)
        self.p_ready_buf.copy_(p_ready)
        self.score_buf.copy_(score_cum)
        self.ans_probs_buf.copy_(ans_probs)
        self.score_sig_buf.copy_(score_sig)

        self.packed_fast_buf[0].copy_(p_yes)
        self.packed_fast_buf[1].copy_(p_ready)
        self.packed_full_buf[:, 0].copy_(p_ready)
        self.packed_full_buf[:, 1:1 + self.K].copy_(ans_probs)
        self.packed_full_buf[:, 1 + self.K:].copy_(score_sig)

    @torch.no_grad()
    def _capture_graph(self, fn) -> torch.cuda.CUDAGraph:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize(self.device)
        return g

    @torch.no_grad()
    def _setup_cuda_graphs(self):
        if not self.use_cuda_graph:
            self.event_exec_mode = "eager"
            self.head_exec_mode = "eager"
            return

        self._gate_graph = self._capture_graph(self._gate_step_fn)

        self.p_gate_buf.fill_(0.5)
        if self.use_early is True or self.use_early is None:
            self._head_graph_early = self._capture_graph(lambda: self._head_step_fn(True))
        if self.use_early is False or self.use_early is None:
            self._head_graph_no_early = self._capture_graph(lambda: self._head_step_fn(False))
        self.head_exec_mode = "cudagraph"

        resolved_event_mode = self.event_mode
        if resolved_event_mode == "auto":
            env_override = os.environ.get(f"TURBO_EVENT_MODE_{self.quantize.upper()}", "").strip().lower()
            if env_override:
                resolved_event_mode = env_override
            else:
                resolved_event_mode = "compile_cg" if self.quant_backend.startswith("torchao.") else "cudagraph"

        self.ring_cache.set_slot(self.Lq_max)
        self._static_mask[:, :, :, self.Lq_max] = 0.0
        self._pos_buf.copy_(self._pos_base)

        if resolved_event_mode == "compile_cg":
            try:
                self._compiled_event_module = torch.compile(
                    self._event_module, mode="default", fullgraph=False
                )
                def _compiled_step():
                    h_out = self._compiled_event_module(self.emit_vec_buf, self._pos_buf, self._static_mask)
                    self.held_h_buf[:, 0, :].copy_(h_out)
                self._event_graph = self._capture_graph(_compiled_step)
                self.event_exec_mode = "compile_default+cudagraph"
                return
            except Exception:
                self._compiled_event_module = None
                self._event_graph = None
                resolved_event_mode = "cudagraph"

        if resolved_event_mode == "compile":
            try:
                self._compiled_event_module = torch.compile(
                    self._event_module, mode="reduce-overhead", fullgraph=False
                )
                for _ in range(3):
                    if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    h_out = self._compiled_event_module(self.emit_vec_buf, self._pos_buf, self._static_mask)
                    self.held_h_buf[:, 0, :].copy_(h_out)
                torch.cuda.synchronize(self.device)
                self.event_exec_mode = "compile_reduce_overhead"
                return
            except Exception:
                self._compiled_event_module = None
                resolved_event_mode = "cudagraph"

        if resolved_event_mode == "cudagraph":
            try:
                self._event_graph = self._capture_graph(self._event_step_fn)
                self.event_exec_mode = "cudagraph"
                return
            except Exception:
                self._event_graph = None
                self.event_exec_mode = "eager"
        else:
            self.event_exec_mode = "eager"

    @torch.no_grad()
    def reset(self):
        """Reset all per-call streaming states in-place (preserves prefix KV & captured CUDA Graphs)."""
        self.n_events = 0
        self.cal_cnt = 0
        self._cal_sum_buf.zero_()

        self.held_h_buf.copy_(self._init_held_h)
        self._static_mask[:, :, :, self.Lq_max:].fill_(float("-inf"))
        self._pos_buf.copy_(self._pos_base)
        self.ring_cache.set_slot(self.Lq_max)
        for kb, vb in zip(self.ring_cache.k_bufs, self.ring_cache.v_bufs):
            kb[:, :, self.Lq_max:, :].zero_()
            vb[:, :, self.Lq_max:, :].zero_()

        self.x_live_buf.zero_()
        self.x_early_buf.zero_()
        self.p_gate_buf.zero_()
        self.gru_buf.zero_()
        self.pros_gru_buf.zero_()
        self.pros_sum_buf.zero_()
        self.pros_w_buf.zero_()
        self.pros_max_buf.zero_()
        self.pros_has_max_buf.zero_()

    def close(self):
        """Release captured CUDA Graph references (underlying UnifiedLiveJev is never mutated)."""
        self._event_graph = None
        self._gate_graph = None
        self._head_graph_early = None
        self._head_graph_no_early = None
        self._compiled_event_module = None

    def _run_event_step(self):
        if self._event_graph is not None:
            self._event_graph.replay()
        elif self._compiled_event_module is not None:
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            h_out = self._compiled_event_module(self.emit_vec_buf, self._pos_buf, self._static_mask)
            self.held_h_buf[:, 0, :].copy_(h_out)
        else:
            self._event_step_fn()

    def _run_head_step(self, has_early: bool):
        if has_early:
            if self._head_graph_early is not None:
                self._head_graph_early.replay()
            else:
                self._head_step_fn(True)
        else:
            if self._head_graph_no_early is not None:
                self._head_graph_no_early.replay()
            else:
                self._head_step_fn(False)

    @torch.no_grad()
    def step(
        self,
        x_flat_1: torch.Tensor,
        x_early_1: Optional[torch.Tensor] = None,
        force_event: Optional[bool] = None,
        return_full: bool = False,
        return_numpy: bool = True,
    ):
        """Step ONE 80 ms z-scored Moshi frame x_flat_1: [8192] (+ optional x_early_1: [8192])."""
        m = self.model
        x_src = x_flat_1.reshape(8192)
        self.x_live_buf[0, 0].copy_(x_src)

        if self._gate_graph is not None:
            self._gate_graph.replay()
        else:
            self._gate_step_fn()

        fired = False
        if force_event is not None:
            if force_event:
                self.emit_vec_buf[0].copy_(self.x_live_buf[0, 0])
                fired = True
        else:
            g_vals = self.p_gate_buf[0, 0].tolist()
            ag = g_vals[0] >= 0.5
            cal = g_vals[1] >= 0.5
            if cal:
                if self.cal_cnt == 0:
                    self._cal_sum_buf.copy_(self.x_live_buf[0, 0])
                else:
                    self._cal_sum_buf.add_(self.x_live_buf[0, 0])
                self.cal_cnt += 1
            if ag:
                self.emit_vec_buf[0].copy_(self.x_live_buf[0, 0])
                fired = True
                if self.cal_cnt >= m.caller_stride:
                    self.cal_cnt = 0
            elif cal and self.cal_cnt >= m.caller_stride:
                torch.div(self._cal_sum_buf, float(self.cal_cnt), out=self.emit_vec_buf[0])
                self.cal_cnt = 0
                fired = True
            elif (not cal) and self.cal_cnt > 0:
                torch.div(self._cal_sum_buf, float(self.cal_cnt), out=self.emit_vec_buf[0])
                self.cal_cnt = 0
                fired = True

        if fired:
            slot = self.Lq_max + (self.n_events % m.w_ev)
            self.ring_cache.set_slot(slot)
            if self.n_events < m.w_ev:
                self._static_mask[:, :, :, slot] = 0.0
            self._pos_buf.copy_(self._pos_base)
            self._pos_buf.add_(self.n_events)
            self._run_event_step()
            self.n_events += 1

        has_early = x_early_1 is not None
        if has_early:
            self.x_early_buf[0, 0].copy_(x_early_1.reshape(self.x_early_buf.shape[-1]))
        self._run_head_step(has_early)

        if not return_numpy:
            if return_full:
                return dict(
                    p_yes=self.p_yes_buf,
                    p_ready=self.p_ready_buf,
                    ans_probs=self.ans_probs_buf,
                    score_cum=self.score_buf,
                    score_sig=self.score_sig_buf,
                    fired=fired,
                )
            return self.p_yes_buf, self.p_ready_buf, fired

        if return_full:
            full_np = self.packed_full_buf.cpu().numpy()
            p_ready = full_np[:, 0].copy()
            ans_p_np = full_np[:, 1:1 + self.K]
            sc_sig_np = full_np[:, 1 + self.K:]
            probs_list: List[np.ndarray] = []
            preds: List[int] = []
            for i in range(self.R):
                k = self.Ks[i]
                if self.is_score_cpu[i]:
                    p = _coral_level_probs_np(sc_sig_np[i, :k - 1])
                else:
                    p = ans_p_np[i, :k].copy()
                probs_list.append(p)
                preds.append(int(np.argmax(p)))
            return dict(
                probs=probs_list,
                pred=np.asarray(preds, dtype=np.int64),
                p_ready=p_ready,
                fired=fired,
            )

        fast_np = self.packed_fast_buf.cpu().numpy()
        return fast_np[0].copy(), fast_np[1].copy(), fired

    def turbo_stats(self) -> Dict[str, object]:
        """Exact structural accounting of fused GEMMs, LoRA bmms, quantization, and graph modes."""
        n_act = self.n_active_layers
        n_qv_fused = sum(1 for layer in self.turbo_layers if layer.has_fused_qv_lora)
        n_q_lora = sum(1 for layer in self.turbo_layers if layer.has_q_lora)
        n_k_lora = sum(1 for layer in self.turbo_layers if layer.has_k_lora)
        n_v_lora = sum(1 for layer in self.turbo_layers if layer.has_v_lora)
        n_o_lora = sum(1 for layer in self.turbo_layers if layer.has_o_lora)
        base_lora_bmms = 2 * (n_q_lora + n_k_lora + n_v_lora + n_o_lora)
        turbo_lora_bmms = base_lora_bmms - n_qv_fused
        return dict(
            n_active_layers=n_act,
            q_count=self.R,
            lq_max=self.Lq_max,
            w_ev=int(self.model.w_ev),
            baseline_qwen_linear_launches=7 * n_act,
            turbo_qwen_linear_launches=4 * n_act,
            qwen_linear_launch_reduction=3 * n_act,
            baseline_qv_lora_a_bmm_launches=2 * n_qv_fused,
            turbo_qv_lora_a_bmm_launches=n_qv_fused,
            baseline_total_lora_bmm_launches=base_lora_bmms,
            turbo_total_lora_bmm_launches=turbo_lora_bmms,
            quantize=self.quantize,
            quant_backend=self.quant_backend,
            quantized_linear_count=self.quantized_linear_count,
            high_precision_components=[
                "lora_adapters", "bridge", "event_gate", "prosody_branch", "answer_head", "ready_defer_head"
            ],
            use_cuda_graph=self.use_cuda_graph,
            event_exec_mode=self.event_exec_mode,
            head_exec_mode=self.head_exec_mode,
            zero_copy_gqa_decode=bool(self.turbo_layers[0].num_kv_groups > 1),
        )


# ---------------------------------------------------------------------------
# 2. Apple Silicon & CPU Edge Acceleration (FastHeadRunner + Fused/MPS + MLX)
# ---------------------------------------------------------------------------

class FastHeadRunner:
    """Exact fp32 accelerated runner for EventGate + Dual-Path ProsodyBranch + DecisionDeferralHead."""

    def __init__(self, model: UnifiedLiveJev, qe: torch.Tensor, oe: torch.Tensor,
                 om: torch.Tensor, is_yn: Optional[torch.Tensor]):
        self.model = model
        self.head = model.head
        self.R = qe.shape[0]
        self.K = oe.shape[1]
        self.pros_dim = int(self.head.pros_dim)
        self.pros_in_dim = int(self.head.pros_in_dim)
        self.d_model = int(self.head.live_proj[0].out_features)
        self.gate_c = int(model.event_gate.n_channels)

        qe_f = qe.detach().float().cpu()
        oe_f = oe.detach().float().cpu()
        self.om = om.detach().bool().cpu()
        self.om_neg = ~self.om

        with torch.inference_mode():
            v_raw = oe_f[..., 1024:] + self.head.opt_fc2(F.gelu(self.head.opt_fc1(oe_f)))
            self.v_opt = F.normalize(v_raw, dim=-1).contiguous()
            self.logit_scale = float(self.head.logit_scale.exp().clamp(max=50.0).item())

            gp, bp = self.head.pros_film(qe_f).chunk(2, dim=-1)
            self.gp1 = (1.0 + gp).contiguous()
            self.bp = bp.contiguous()
            self.g_pros = torch.sigmoid(self.head.pros_q_gate(qe_f)).contiguous()
            self.g_yn = torch.sigmoid(self.head.pros_yn_gate(qe_f)).contiguous()
            self.g_sc = torch.sigmoid(self.head.pros_sc_gate(qe_f)).contiguous()

            gi, bi = self.head.ready_film_in(qe_f).chunk(2, dim=-1)
            self.gi1 = (1.0 + gi).contiguous()
            self.bi = bi.contiguous()

            go, bo = self.head.ready_film_out(qe_f).chunk(2, dim=-1)
            self.go1 = (1.0 + go).contiguous()
            self.bo = bo.contiguous()

            self.ready_q = self.head.ready_q(qe_f).contiguous()

            raw_cuts = self.head.score_cuts(qe_f)
            c0 = raw_cuts[:, :1]
            deltas = F.softplus(raw_cuts[:, 1:]) + 0.05
            self.cuts = torch.cat([c0, c0 + torch.cumsum(deltas, dim=-1)], dim=-1).contiguous()

            # Fuse the two full-8192 frame projections (event_gate + live_proj) into one matvec,
            # while running pros_proj strictly on L25 (first pros_in_dim=4096 dims).
            eg_lin = model.event_gate.proj
            lv_lin = self.head.live_proj[0]
            self.W_full = torch.cat([
                eg_lin.weight.detach().float().cpu(),
                lv_lin.weight.detach().float().cpu(),
            ], dim=0).contiguous()
            self.b_full = torch.cat([
                eg_lin.bias.detach().float().cpu(),
                lv_lin.bias.detach().float().cpu(),
            ], dim=0).contiguous()

        if is_yn is None:
            self.use_all_yn = (self.K == 2)
            self.yn_mask_f: Optional[torch.Tensor] = None
        else:
            yn_b = is_yn.detach().bool().cpu()
            self.use_all_yn = bool(yn_b.all().item())
            self.yn_mask_f = yn_b[:, None].float().contiguous() if bool(yn_b.any().item()) else None

        self.gru_state: Optional[torch.Tensor] = None
        self.pros_gru_state: Optional[torch.Tensor] = None
        self.pros_acc_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self.lm_h_cache: Optional[torch.Tensor] = None

    def reset_state(self, held_h: torch.Tensor):
        self.gru_state = None
        self.pros_gru_state = None
        self.pros_acc_state = None
        self.update_held_h(held_h)

    @torch.inference_mode()
    def update_held_h(self, held_h: torch.Tensor):
        self.held_h = held_h.float().contiguous()
        self.lm_h_cache = self.head.lm_proj(self.held_h).contiguous()

    @torch.inference_mode()
    def project_frame_x(
        self, x1: torch.Tensor, x_early_1: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused per-frame projections for event_gate, live_proj, and Dual-Path ProsodyBranch."""
        y_full = F.linear(x1, self.W_full, self.b_full)
        c0 = self.gate_c
        p_gate_1 = torch.sigmoid(y_full[:c0])
        if self.gate_c == 1:
            p_gate_1 = torch.stack([p_gate_1[0], torch.zeros((), dtype=torch.float32)])
        live_h = self.head.live_proj[1](y_full[c0:]).unsqueeze(0)  # [1, d_model]

        p_in = self.head.pros_proj(x1[:self.pros_in_dim]).view(1, 1, self.pros_dim)
        if x_early_1 is not None:
            xe = x_early_1.detach().to(device="cpu", dtype=torch.float32).reshape(1, 1, -1)
            p_in = p_in + self.head.pros_early_alpha.detach().cpu() * self.head.pros_early_proj(xe)
        return p_gate_1, p_in, live_h

    @torch.inference_mode()
    def step_head(self, p_gate_1: torch.Tensor, p_in: torch.Tensor,
                  live_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.head
        # 0. Shared Dual-Path causal ProsodyBranch ([1, 1, pros_dim])
        p_gru, self.pros_gru_state = h.pros_gru(p_in, self.pros_gru_state)
        w_cal = p_gate_1[1].clamp(0.0, 1.0).view(1, 1, 1)
        p_mean, p_max, self.pros_acc_state = h._prosody_accum(p_in, w_cal, self.pros_acc_state)
        p_fused = h.pros_fuse(torch.cat([p_gru, p_mean, p_max], dim=-1))[0, 0]  # [pros_dim]
        p_mod = p_fused.unsqueeze(0) * self.gp1 + self.bp  # [R, pros_dim]
        hf_eff = self.held_h + self.g_pros * h.pros_out(p_mod)  # [R, 1024]

        # 1. Semantic + Prosodic answer logits
        h_norm = h.ans_ln(hf_eff)
        u_raw = hf_eff + h.ans_fc2(F.gelu(h.ans_fc1(h_norm)))
        u = F.normalize(u_raw, dim=-1)
        ans_logits = torch.bmm(self.v_opt, u.unsqueeze(-1)).squeeze(-1) * self.logit_scale
        if self.K >= 2:
            if self.use_all_yn:
                dyn = h.direct_yn(h_norm) + self.g_yn * h.pros_yn(p_mod)
                if self.K == 2:
                    ans_logits = ans_logits + dyn
                else:
                    ans_logits[:, :2] = ans_logits[:, :2] + dyn
            elif self.yn_mask_f is not None:
                dyn = h.direct_yn(h_norm) + self.g_yn * h.pros_yn(p_mod)
                ans_logits[:, :2] = ans_logits[:, :2] + dyn * self.yn_mask_f
        ans_logits = ans_logits.masked_fill(self.om_neg, -1e4)

        # CORAL ordinal cumulative logits + direct prosody residual
        score_cum = (h.score_proj(h_norm) + self.g_sc * h.pros_sc(p_mod)) - self.cuts

        # 2. Temporal READY/DEFER path (cached lm_h_cache)
        gate_h = h.gate_proj(p_gate_1.unsqueeze(0))
        live_plus_gate = live_h + gate_h
        fused = h.fuse_ln(self.lm_h_cache + live_plus_gate)
        inp = (fused * self.gi1 + self.bi).unsqueeze(1)
        z, self.gru_state = h.gru(inp, self.gru_state)
        z_mod = h.ready_ln(z[:, 0, :]) * self.go1 + self.bo
        live_mod = live_plus_gate * self.go1
        rh = F.gelu(h.ready_h(z_mod) + self.ready_q + h.ready_s(live_mod))
        rh = rh + F.gelu(h.ready_h2(rh))
        ready_logits = h.ready_out(rh)
        return ans_logits, ready_logits, score_cum


class _FusedQwen3Layer(nn.Module):
    """Fused QKV + Fused GateUp + Fused Q/V LoRA + Zero-Copy GQA Qwen3 layer for CPU/MPS."""

    def __init__(self, orig_layer: nn.Module, w_route: torch.Tensor, top_k: int,
                 device: torch.device, dtype: torch.dtype, quantize_int8: bool = False):
        super().__init__()
        attn = orig_layer.self_attn
        mlp = orig_layer.mlp

        self.head_dim = attn.head_dim
        self.quantize_int8 = quantize_int8
        self.num_q_heads = attn.config.num_attention_heads
        self.num_kv_heads = attn.config.num_key_value_heads
        self.gqa_groups = self.num_q_heads // self.num_kv_heads
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5

        self.in_ln_w = orig_layer.input_layernorm.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.in_ln_eps = float(orig_layer.input_layernorm.variance_epsilon)
        self.post_ln_w = orig_layer.post_attention_layernorm.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.post_ln_eps = float(orig_layer.post_attention_layernorm.variance_epsilon)
        self.q_norm_w = attn.q_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.q_norm_eps = float(attn.q_norm.variance_epsilon)
        self.k_norm_w = attn.k_norm.weight.detach().to(device=device, dtype=dtype).contiguous()
        self.k_norm_eps = float(attn.k_norm.variance_epsilon)

        def _base_w(mod):
            return (mod.base.weight if hasattr(mod, "base") else mod.weight).detach().float().cpu()

        w_q = _base_w(attn.q_proj)
        w_k = _base_w(attn.k_proj)
        w_v = _base_w(attn.v_proj)
        w_o = _base_w(attn.o_proj)
        w_gate = _base_w(mlp.gate_proj)
        w_up = _base_w(mlp.up_proj)
        w_down = _base_w(mlp.down_proj)
        self.inter_dim = w_gate.shape[0]

        lin_dtype = torch.float32 if quantize_int8 else dtype
        lin_dev = torch.device("cpu") if quantize_int8 else device

        self.qkv_proj = nn.Linear(w_q.shape[1], w_q.shape[0] + w_k.shape[0] + w_v.shape[0], bias=False)
        self.qkv_proj.weight.data.copy_(torch.cat([w_q, w_k, w_v], dim=0))
        self.qkv_proj.to(device=lin_dev, dtype=lin_dtype)

        self.o_proj = nn.Linear(w_o.shape[1], w_o.shape[0], bias=False)
        self.o_proj.weight.data.copy_(w_o)
        self.o_proj.to(device=lin_dev, dtype=lin_dtype)

        self.gate_up_proj = nn.Linear(w_gate.shape[1], w_gate.shape[0] + w_up.shape[0], bias=False)
        self.gate_up_proj.weight.data.copy_(torch.cat([w_gate, w_up], dim=0))
        self.gate_up_proj.to(device=lin_dev, dtype=lin_dtype)

        self.down_proj = nn.Linear(w_down.shape[1], w_down.shape[0], bias=False)
        self.down_proj.weight.data.copy_(w_down)
        self.down_proj.to(device=lin_dev, dtype=lin_dtype)

        if quantize_int8:
            torch.backends.quantized.engine = "qnnpack"
            self.qkv_proj = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(self.qkv_proj), {nn.Linear}, dtype=torch.qint8)[0]
            self.o_proj = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(self.o_proj), {nn.Linear}, dtype=torch.qint8)[0]
            self.gate_up_proj = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(self.gate_up_proj), {nn.Linear}, dtype=torch.qint8)[0]
            self.down_proj = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(self.down_proj), {nn.Linear}, dtype=torch.qint8)[0]

        lora_dt = torch.float32 if quantize_int8 else dtype
        A_q, B_q = _pack_lora_fast(attn.q_proj, w_route, top_k, lora_dt, device=device)
        A_v, B_v = _pack_lora_fast(attn.v_proj, w_route, top_k, lora_dt, device=device)
        A_o, B_o = _pack_lora_fast(attn.o_proj, w_route, top_k, lora_dt, device=device)
        self.kr = A_q.shape[-1]
        self.A_qv = torch.cat([A_q, A_v], dim=-1).contiguous()
        self.B_q = B_q
        self.B_v = B_v
        self.A_o = A_o
        self.B_o = B_o

    def forward_prefill(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                        cmask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        R, L, _ = h.shape
        x = _rms_norm(h, self.in_ln_w, self.in_ln_eps)
        qkv = self.qkv_proj(x)
        h_qv = torch.bmm(x, self.A_qv)
        dq = torch.bmm(h_qv[:, :, :self.kr], self.B_q)
        dv = torch.bmm(h_qv[:, :, self.kr:], self.B_v)

        q = qkv[:, :, :self.q_dim] + dq
        k = qkv[:, :, self.q_dim:self.q_dim + self.kv_dim]
        v = qkv[:, :, self.q_dim + self.kv_dim:] + dv

        q = _rms_norm(q.view(R, L, self.num_q_heads, self.head_dim), self.q_norm_w, self.q_norm_eps).transpose(1, 2)
        k = _rms_norm(k.view(R, L, self.num_kv_heads, self.head_dim), self.k_norm_w, self.k_norm_eps).transpose(1, 2)
        v = v.view(R, L, self.num_kv_heads, self.head_dim).transpose(1, 2).contiguous()

        q, k = _apply_rope(q, k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=cmask, scale=self.scaling, enable_gqa=True
        )
        attn_out = attn_out.transpose(1, 2).reshape(R, L, self.q_dim).contiguous()

        o = self.o_proj(attn_out) + torch.bmm(torch.bmm(attn_out, self.A_o), self.B_o)
        h = h + o

        xm = _rms_norm(h, self.post_ln_w, self.post_ln_eps)
        gu = self.gate_up_proj(xm)
        gate = gu[:, :, :self.inter_dim]
        up = gu[:, :, self.inter_dim:]
        h = h + self.down_proj(F.silu(gate) * up)
        return h, k, v

    def forward_decode_1(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                         k_buf: torch.Tensor, v_buf: torch.Tensor, slot: int,
                         attn_mask: torch.Tensor) -> torch.Tensor:
        R = h.shape[0]
        x = _rms_norm(h, self.in_ln_w, self.in_ln_eps)
        if self.quantize_int8:
            qkv = self.qkv_proj(x.unsqueeze(1)).squeeze(1)
        else:
            qkv = self.qkv_proj(x)
        h_qv = torch.bmm(x.unsqueeze(1), self.A_qv)
        dq = torch.bmm(h_qv[:, :, :self.kr], self.B_q).squeeze(1)
        dv = torch.bmm(h_qv[:, :, self.kr:], self.B_v).squeeze(1)

        q = qkv[:, :self.q_dim] + dq
        k = qkv[:, self.q_dim:self.q_dim + self.kv_dim]
        v = qkv[:, self.q_dim + self.kv_dim:] + dv

        q = _rms_norm(q.view(R, self.num_q_heads, 1, self.head_dim), self.q_norm_w, self.q_norm_eps)
        k = _rms_norm(k.view(R, self.num_kv_heads, 1, self.head_dim), self.k_norm_w, self.k_norm_eps)
        v = v.view(R, self.num_kv_heads, 1, self.head_dim)

        q, k = _apply_rope(q, k, cos, sin)

        k_buf[:, :, slot:slot + 1, :] = k
        v_buf[:, :, slot:slot + 1, :] = v

        attn_out = F.scaled_dot_product_attention(
            q, k_buf, v_buf, attn_mask=attn_mask, scale=self.scaling, enable_gqa=True
        )
        attn_out = attn_out.reshape(R, self.q_dim)

        if self.quantize_int8:
            o_base = self.o_proj(attn_out.unsqueeze(1)).squeeze(1)
        else:
            o_base = self.o_proj(attn_out)
        o = o_base + torch.bmm(torch.bmm(attn_out.unsqueeze(1), self.A_o), self.B_o).squeeze(1)
        h = h + o

        xm = _rms_norm(h, self.post_ln_w, self.post_ln_eps)
        if self.quantize_int8:
            gu = self.gate_up_proj(xm.unsqueeze(1)).squeeze(1)
            act = F.silu(gu[:, :self.inter_dim]) * gu[:, self.inter_dim:]
            h = h + self.down_proj(act.unsqueeze(1)).squeeze(1)
        else:
            gu = self.gate_up_proj(xm)
            h = h + self.down_proj(F.silu(gu[:, :self.inter_dim]) * gu[:, self.inter_dim:])
        return h


class FusedQwen3EventRunner:
    """Fused 24-layer Qwen3 event runner for PyTorch CPU (`fp32`/`fp16`/`bf16`/`qnnpack_int8`) & MPS."""

    def __init__(self, model: UnifiedLiveJev, q_prefixes: List[torch.Tensor],
                 w_route: torch.Tensor, device: torch.device, dtype: torch.dtype,
                 quantize_int8: bool = False):
        self.device = torch.device(device)
        self.dtype = torch.float32 if quantize_int8 else dtype
        self.quantize_int8 = quantize_int8
        self.R = len(q_prefixes)
        self.Lqs = [p.shape[0] for p in q_prefixes]
        self.Lq_max = max(self.Lqs)
        self.w_ev = model.w_ev
        self.tot_len = self.Lq_max + self.w_ev

        orig_layers = model.qwen.layers[model.start_layer:model.end_layer]
        self.n_act = len(orig_layers)
        self.layers = [
            _FusedQwen3Layer(l, w_route, model.top_k, self.device, self.dtype, quantize_int8=quantize_int8)
            for l in orig_layers
        ]
        self.out_norm_w = model.out_norm.weight.detach().to(device=self.device, dtype=self.dtype).contiguous()
        self.out_norm_eps = float(getattr(model.out_norm, "variance_epsilon", getattr(model.out_norm, "eps", 1e-6)))

        self.inv_freq = model.qwen.rotary_emb.inv_freq.detach().float().to(self.device)
        self.attn_scaling = float(getattr(model.qwen.rotary_emb, "attention_scaling", 1.0))

        self.q_prefixes = [p.detach().to(device=self.device, dtype=self.dtype) for p in q_prefixes]
        self._pos_base = torch.tensor([[lq] for lq in self.Lqs], device=self.device, dtype=torch.float32)

        self.k_bufs: List[torch.Tensor] = []
        self.v_bufs: List[torch.Tensor] = []
        self._static_mask: Optional[torch.Tensor] = None

    def _rope(self, pos_ids_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = pos_ids_f.unsqueeze(-1) * self.inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.attn_scaling).to(self.dtype).unsqueeze(1)
        sin = (emb.sin() * self.attn_scaling).to(self.dtype).unsqueeze(1)
        return cos, sin

    @torch.inference_mode()
    def reset(self) -> torch.Tensor:
        R, Lq_max, tot_len = self.R, self.Lq_max, self.tot_len
        h = torch.zeros(R, Lq_max, 1024, device=self.device, dtype=self.dtype)
        pos_ids = torch.zeros(R, Lq_max, device=self.device, dtype=torch.float32)
        prefix_valid = torch.zeros(R, Lq_max, device=self.device, dtype=torch.bool)
        cmask = torch.full((R, 1, Lq_max, Lq_max), float("-inf"), device=self.device, dtype=self.dtype)

        for i, (qp, Lq) in enumerate(zip(self.q_prefixes, self.Lqs)):
            pad = Lq_max - Lq
            h[i, pad:] = qp
            pos_ids[i, pad:] = torch.arange(Lq, device=self.device, dtype=torch.float32)
            prefix_valid[i, pad:] = True
            idx = torch.arange(Lq, device=self.device)
            tri = idx[None, :] <= idx[:, None]
            cmask[i, 0, pad:, pad:] = torch.where(
                tri,
                torch.zeros((), device=self.device, dtype=self.dtype),
                torch.full((), float("-inf"), device=self.device, dtype=self.dtype),
            )
            for p_idx in range(pad):
                cmask[i, 0, p_idx, p_idx] = 0.0

        cos, sin = self._rope(pos_ids)
        H_kv = self.layers[0].num_kv_heads
        D_h = self.layers[0].head_dim

        self.k_bufs = []
        self.v_bufs = []
        for layer in self.layers:
            h, k, v = layer.forward_prefill(h, cos, sin, cmask)
            kb = torch.zeros(R, H_kv, tot_len, D_h, device=self.device, dtype=self.dtype)
            vb = torch.zeros(R, H_kv, tot_len, D_h, device=self.device, dtype=self.dtype)
            kb[:, :, :Lq_max, :].copy_(k)
            vb[:, :, :Lq_max, :].copy_(v)
            self.k_bufs.append(kb)
            self.v_bufs.append(vb)

        h_out = _rms_norm(h[:, -1, :], self.out_norm_w, self.out_norm_eps)
        self._static_mask = torch.full((R, 1, 1, tot_len), float("-inf"), device=self.device, dtype=self.dtype)
        self._static_mask[:, 0, 0, :Lq_max] = torch.where(
            prefix_valid,
            torch.zeros((), device=self.device, dtype=self.dtype),
            torch.full((), float("-inf"), device=self.device, dtype=self.dtype),
        )
        return h_out.float().cpu()

    @torch.inference_mode()
    def step_event(self, e_l04_cpu: torch.Tensor, n_events: int) -> torch.Tensor:
        slot = self.Lq_max + (n_events % self.w_ev)
        if n_events < self.w_ev:
            self._static_mask[:, :, :, slot] = 0.0
        h = e_l04_cpu.to(device=self.device, dtype=self.dtype).expand(self.R, 1024).contiguous()
        pos_f = self._pos_base + float(n_events)
        cos, sin = self._rope(pos_f)
        for li, layer in enumerate(self.layers):
            h = layer.forward_decode_1(h, cos, sin, self.k_bufs[li], self.v_bufs[li], slot, self._static_mask)
        h_out = _rms_norm(h, self.out_norm_w, self.out_norm_eps)
        return h_out.float().cpu()


class MlxQwen3EventRunner:
    """Compiled Apple Silicon MLX Metal GPU event runner (fp16, q8, or q4 on frozen Qwen3)."""

    def __init__(self, model: UnifiedLiveJev, q_prefixes: List[torch.Tensor],
                 w_route: torch.Tensor, bits: Optional[int] = None, group_size: int = 64,
                 use_compile: bool = True, mlx_device: str = "gpu"):
        import mlx.core as mx
        self.mx = mx
        self.mlx_dev = mx.cpu if mlx_device == "cpu" else mx.gpu
        self.bits = bits
        self.group_size = int(group_size)
        self.R = len(q_prefixes)
        self.Lqs = [p.shape[0] for p in q_prefixes]
        self.Lq_max = max(self.Lqs)
        self.w_ev = model.w_ev
        self.tot_len = self.Lq_max + self.w_ev

        orig_layers = model.qwen.layers[model.start_layer:model.end_layer]
        self.n_act = len(orig_layers)
        attn0 = orig_layers[0].self_attn
        self.head_dim = attn0.head_dim
        self.num_q_heads = attn0.config.num_attention_heads
        self.num_kv_heads = attn0.config.num_key_value_heads
        self.gqa_groups = self.num_q_heads // self.num_kv_heads
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = orig_layers[0].mlp.gate_proj.out_features
        self.scaling = self.head_dim ** -0.5

        def _t2mx(t: torch.Tensor, dt=mx.float16):
            return mx.array(t.detach().float().cpu().numpy()).astype(dt)

        def _base_w(mod):
            return (mod.base.weight if hasattr(mod, "base") else mod.weight).detach().float().cpu()

        def _pack_lin(w_t: torch.Tensor):
            w_mx = _t2mx(w_t, mx.float16)
            if self.bits is not None:
                with mx.stream(self.mlx_dev):
                    return mx.quantize(w_mx, group_size=self.group_size, bits=self.bits)
            return w_mx

        self.layer_params = []
        for l in orig_layers:
            attn = l.self_attn
            mlp = l.mlp
            w_qkv = torch.cat([_base_w(attn.q_proj), _base_w(attn.k_proj), _base_w(attn.v_proj)], dim=0)
            w_o = _base_w(attn.o_proj)
            w_gu = torch.cat([_base_w(mlp.gate_proj), _base_w(mlp.up_proj)], dim=0)
            w_down = _base_w(mlp.down_proj)

            A_q, B_q = _pack_lora_fast(attn.q_proj, w_route, model.top_k, torch.float32, device=torch.device("cpu"))
            A_v, B_v = _pack_lora_fast(attn.v_proj, w_route, model.top_k, torch.float32, device=torch.device("cpu"))
            A_o, B_o = _pack_lora_fast(attn.o_proj, w_route, model.top_k, torch.float32, device=torch.device("cpu"))
            self.kr = A_q.shape[-1]

            self.layer_params.append({
                "in_ln_w": _t2mx(l.input_layernorm.weight),
                "in_ln_eps": float(l.input_layernorm.variance_epsilon),
                "post_ln_w": _t2mx(l.post_attention_layernorm.weight),
                "post_ln_eps": float(l.post_attention_layernorm.variance_epsilon),
                "q_norm_w": _t2mx(attn.q_norm.weight),
                "q_norm_eps": float(attn.q_norm.variance_epsilon),
                "k_norm_w": _t2mx(attn.k_norm.weight),
                "k_norm_eps": float(attn.k_norm.variance_epsilon),
                "qkv": _pack_lin(w_qkv),
                "o": _pack_lin(w_o),
                "gu": _pack_lin(w_gu),
                "down": _pack_lin(w_down),
                "A_qv": _t2mx(torch.cat([A_q, A_v], dim=-1)),
                "B_q": _t2mx(B_q),
                "B_v": _t2mx(B_v),
                "A_o": _t2mx(A_o),
                "B_o": _t2mx(B_o),
            })

        self.out_norm_w = _t2mx(model.out_norm.weight)
        self.out_norm_eps = float(getattr(model.out_norm, "variance_epsilon", getattr(model.out_norm, "eps", 1e-6)))
        self.inv_freq = mx.array(model.qwen.rotary_emb.inv_freq.detach().float().cpu().numpy(), dtype=mx.float32)
        self.attn_scaling = float(getattr(model.qwen.rotary_emb, "attention_scaling", 1.0))
        self.q_prefixes = [_t2mx(p) for p in q_prefixes]
        self._pos_base = mx.array([[float(lq)] for lq in self.Lqs], dtype=mx.float32)

        mx.eval(self.out_norm_w, self.inv_freq, self._pos_base, self.q_prefixes)
        for lp in self.layer_params:
            mx.eval(lp["in_ln_w"], lp["post_ln_w"], lp["q_norm_w"], lp["k_norm_w"],
                    lp["qkv"], lp["o"], lp["gu"], lp["down"],
                    lp["A_qv"], lp["B_q"], lp["B_v"], lp["A_o"], lp["B_o"])

        self.use_compile = use_compile
        if self.mlx_dev == mx.gpu and use_compile:
            self._silu_mul_fn = mx.compile(self._silu_mul)
            self._rope_apply_fn = mx.compile(self._apply_rope)
        else:
            self._silu_mul_fn = self._silu_mul
            self._rope_apply_fn = self._apply_rope
        self.k_caches: List = []
        self.v_caches: List = []
        self._step_masks: List = []

    def _silu_mul(self, gu):
        mx = self.mx
        gate = gu[:, :self.inter_dim]
        up = gu[:, self.inter_dim:]
        return gate * mx.sigmoid(gate) * up

    def _lin(self, x, w):
        mx = self.mx
        if self.bits is not None:
            wq, scales, biases = w
            return mx.quantized_matmul(x, wq, scales, biases, transpose=True,
                                       group_size=self.group_size, bits=self.bits)
        return x @ w.T

    def _rms(self, x, w, eps: float):
        return self.mx.fast.rms_norm(x, w, eps)

    def _rope(self, pos_f):
        mx = self.mx
        freqs = mx.expand_dims(pos_f, -1) * self.inv_freq[None, None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = (mx.cos(emb) * self.attn_scaling).astype(mx.float16)[:, None, :, :]
        sin = (mx.sin(emb) * self.attn_scaling).astype(mx.float16)[:, None, :, :]
        return cos, sin

    def _apply_rope(self, q, k, cos, sin):
        mx = self.mx
        half = self.head_dim // 2
        q_rot = mx.concatenate([-q[..., half:], q[..., :half]], axis=-1)
        k_rot = mx.concatenate([-k[..., half:], k[..., :half]], axis=-1)
        return q * cos + q_rot * sin, k * cos + k_rot * sin

    def _decode_step_eager_fused(self, e_l04, slot: int, n_ev_f, mask):
        mx = self.mx
        R = self.R
        h = mx.broadcast_to(e_l04, (R, 1024))
        cos, sin = self._rope(self._pos_base + n_ev_f)

        for li, lp in enumerate(self.layer_params):
            x = self._rms(h, lp["in_ln_w"], lp["in_ln_eps"])
            qkv = self._lin(x, lp["qkv"])
            h_qv = x[:, None, :] @ lp["A_qv"]
            dq = (h_qv[:, :, :self.kr] @ lp["B_q"])[:, 0, :]
            dv = (h_qv[:, :, self.kr:] @ lp["B_v"])[:, 0, :]

            q = qkv[:, :self.q_dim] + dq
            k = qkv[:, self.q_dim:self.q_dim + self.kv_dim]
            v = qkv[:, self.q_dim + self.kv_dim:] + dv

            q = self._rms(q.reshape(R, self.num_q_heads, 1, self.head_dim), lp["q_norm_w"], lp["q_norm_eps"])
            k = self._rms(k.reshape(R, self.num_kv_heads, 1, self.head_dim), lp["k_norm_w"], lp["k_norm_eps"])
            v = v.reshape(R, self.num_kv_heads, 1, self.head_dim)
            q, k = self._rope_apply_fn(q, k, cos, sin)

            kb = self.k_caches[li]
            vb = self.v_caches[li]
            kb[:, :, slot:slot + 1, :] = k
            vb[:, :, slot:slot + 1, :] = v

            attn_out = mx.fast.scaled_dot_product_attention(q, kb, vb, scale=self.scaling, mask=mask)
            attn_out = attn_out.reshape(R, self.q_dim)

            o = self._lin(attn_out, lp["o"]) + ((attn_out[:, None, :] @ lp["A_o"]) @ lp["B_o"])[:, 0, :]
            h = h + o

            xm = self._rms(h, lp["post_ln_w"], lp["post_ln_eps"])
            gu = self._lin(xm, lp["gu"])
            h = h + self._lin(self._silu_mul_fn(gu), lp["down"])

        return self._rms(h, self.out_norm_w, self.out_norm_eps).astype(mx.float32)

    def reset(self) -> torch.Tensor:
        mx = self.mx
        R, Lq_max, tot_len = self.R, self.Lq_max, self.tot_len
        h_np = np.zeros((R, Lq_max, 1024), dtype=np.float16)
        pos_np = np.zeros((R, Lq_max), dtype=np.float32)
        valid_np = np.zeros((R, Lq_max), dtype=bool)
        cmask_np = np.full((R, 1, Lq_max, Lq_max), -np.inf, dtype=np.float16)

        for i, (qp, Lq) in enumerate(zip(self.q_prefixes, self.Lqs)):
            pad = Lq_max - Lq
            h_np[i, pad:] = np.array(qp)
            pos_np[i, pad:] = np.arange(Lq, dtype=np.float32)
            valid_np[i, pad:] = True
            tri = np.tril(np.ones((Lq, Lq), dtype=bool))
            cmask_np[i, 0, pad:, pad:] = np.where(tri, 0.0, -np.inf).astype(np.float16)
            for p_idx in range(pad):
                cmask_np[i, 0, p_idx, p_idx] = 0.0

        with mx.stream(self.mlx_dev):
            h = mx.array(h_np)
            cos, sin = self._rope(mx.array(pos_np))
            cmask = mx.array(cmask_np)

            self.k_caches, self.v_caches = [], []
            zeros_tail = mx.zeros((R, self.num_kv_heads, self.w_ev, self.head_dim), dtype=mx.float16)
            for lp in self.layer_params:
                x = self._rms(h, lp["in_ln_w"], lp["in_ln_eps"])
                qkv = self._lin(x, lp["qkv"])
                h_qv = x @ lp["A_qv"]
                dq = h_qv[:, :, :self.kr] @ lp["B_q"]
                dv = h_qv[:, :, self.kr:] @ lp["B_v"]

                q = qkv[:, :, :self.q_dim] + dq
                k = qkv[:, :, self.q_dim:self.q_dim + self.kv_dim]
                v = qkv[:, :, self.q_dim + self.kv_dim:] + dv

                q = self._rms(q.reshape(R, Lq_max, self.num_q_heads, self.head_dim), lp["q_norm_w"], lp["q_norm_eps"]).transpose(0, 2, 1, 3)
                k = self._rms(k.reshape(R, Lq_max, self.num_kv_heads, self.head_dim), lp["k_norm_w"], lp["k_norm_eps"]).transpose(0, 2, 1, 3)
                v = v.reshape(R, Lq_max, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
                q, k = self._apply_rope(q, k, cos, sin)

                attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=cmask)
                attn_out = attn_out.transpose(0, 2, 1, 3).reshape(R, Lq_max, self.q_dim)

                o = self._lin(attn_out, lp["o"]) + (attn_out @ lp["A_o"]) @ lp["B_o"]
                h = h + o

                xm = self._rms(h, lp["post_ln_w"], lp["post_ln_eps"])
                gu = self._lin(xm, lp["gu"])
                gate = gu[:, :, :self.inter_dim]
                up = gu[:, :, self.inter_dim:]
                h = h + self._lin(gate * mx.sigmoid(gate) * up, lp["down"])

                self.k_caches.append(mx.concatenate([k, zeros_tail], axis=2))
                self.v_caches.append(mx.concatenate([v, zeros_tail], axis=2))

            h_out = self._rms(h[:, -1, :], self.out_norm_w, self.out_norm_eps).astype(mx.float32)

        base_m = np.full((R, 1, 1, tot_len), -np.inf, dtype=np.float16)
        base_m[:, 0, 0, :Lq_max] = np.where(valid_np, 0.0, -np.inf).astype(np.float16)
        self._step_masks = []
        cur = base_m.copy()
        for s in range(self.w_ev):
            cur[:, 0, 0, Lq_max + s] = 0.0
            self._step_masks.append(mx.array(cur.copy()))

        mx.eval(h_out, self.k_caches, self.v_caches, self._step_masks)
        return torch.from_numpy(np.array(h_out, copy=True))

    def step_event(self, e_l04_cpu: torch.Tensor, n_events: int) -> torch.Tensor:
        mx = self.mx
        slot = self.Lq_max + (n_events % self.w_ev)
        attn_m = self._step_masks[min(n_events, self.w_ev - 1)]
        e_mx = mx.array(e_l04_cpu.numpy()).astype(mx.float16)
        n_ev_f = mx.array(float(n_events), dtype=mx.float32)
        with mx.stream(self.mlx_dev):
            h_out = self._decode_step_eager_fused(e_mx, slot, n_ev_f, attn_m)
        mx.eval(h_out, self.k_caches, self.v_caches)
        return torch.from_numpy(np.array(h_out, copy=True))


VALID_EDGE_BACKENDS = (
    "cpu_fused_fp32",
    "cpu_fused_fp16",
    "cpu_fused_bf16",
    "cpu_qnnpack_int8",
    "mps_fused_fp32",
    "mps_fused_fp16",
    "mps_fused_bf16",
    "mlx_fp16",
    "mlx_q8",
    "mlx_q4",
    "mlx_cpu_fp16",
    "mlx_cpu_q8",
    "mlx_cpu_q4",
)


class EdgeTurboStreamingLiveJev:
    """Drop-in Apple Silicon / CPU accelerated replacement for `StreamingUnifiedLiveJev`.

    Supports `cpu_fused_fp32`, `cpu_fused_fp16`, `cpu_fused_bf16`, `cpu_qnnpack_int8`,
    `mps_fused_fp32`, `mps_fused_fp16`, `mps_fused_bf16`, `mlx_fp16`, `mlx_q8`, and `mlx_q4`.
    """

    def __init__(self, model: UnifiedLiveJev, q_prefixes: List[torch.Tensor],
                 qe: torch.Tensor, oe: torch.Tensor, om: torch.Tensor,
                 backend: str = "cpu_fused_fp16",
                 is_yn: Optional[torch.Tensor] = None,
                 is_score: Optional[torch.Tensor] = None,
                 Ks: Optional[List[int]] = None,
                 mlx_group_size: int = 64):
        if backend not in VALID_EDGE_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {VALID_EDGE_BACKENDS}")
        self.model = model
        self.backend = backend
        self.R = len(q_prefixes)
        self.is_score = (is_score.detach().bool().cpu() if is_score is not None
                         else torch.zeros(self.R, dtype=torch.bool))
        self.Ks = Ks if Ks is not None else [int(om[i].sum().item()) for i in range(self.R)]

        with torch.inference_mode():
            self.w_route, _ = model.route_questions(qe.float().cpu())

        self.head_runner = FastHeadRunner(model, qe, oe, om, is_yn)

        if backend == "cpu_fused_fp32":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("cpu"), torch.float32)
        elif backend == "cpu_fused_fp16":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("cpu"), torch.float16)
        elif backend == "cpu_fused_bf16":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("cpu"), torch.bfloat16)
        elif backend == "cpu_qnnpack_int8":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("cpu"), torch.float32, quantize_int8=True)
        elif backend == "mps_fused_fp32":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("mps"), torch.float32)
        elif backend == "mps_fused_fp16":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("mps"), torch.float16)
        elif backend == "mps_fused_bf16":
            self.event_runner = FusedQwen3EventRunner(model, q_prefixes, self.w_route, torch.device("mps"), torch.bfloat16)
        elif backend == "mlx_fp16":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=None, mlx_device="gpu")
        elif backend == "mlx_q8":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=8, group_size=mlx_group_size, mlx_device="gpu")
        elif backend == "mlx_q4":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=4, group_size=mlx_group_size, mlx_device="gpu")
        elif backend == "mlx_cpu_fp16":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=None, mlx_device="cpu")
        elif backend == "mlx_cpu_q8":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=8, group_size=mlx_group_size, mlx_device="cpu")
        elif backend == "mlx_cpu_q4":
            self.event_runner = MlxQwen3EventRunner(model, q_prefixes, self.w_route, bits=4, group_size=mlx_group_size, mlx_device="cpu")

        self.bridge_w = model.bridge.linear.weight.detach().float().cpu().contiguous()
        self.bridge_b = model.bridge.linear.bias.detach().float().cpu().contiguous()
        self.caller_stride = model.caller_stride
        self.reset()

    @classmethod
    def from_questions(
        cls,
        model: UnifiedLiveJev,
        tok,
        questions: Sequence[Union[str, Dict]],
        backend: str = "cpu_fused_fp16",
        device: Optional[Union[str, torch.device]] = None,
        mlx_group_size: int = 64,
    ) -> "EdgeTurboStreamingLiveJev":
        """Build an EdgeTurbo streaming session from yes_no, choice, and/or score question specs.

        Automatically applies Option-Aware Choice prefixes (`format_question_prefix`) to every `choice` question.
        """
        dev = torch.device(device) if device is not None else next(model.bridge.parameters()).device
        prep = prepare_questions(model, tok, questions, device=dev)
        return cls(
            model,
            prep["q_prefixes"],
            prep["qe"],
            prep["oe"],
            prep["om"],
            backend=backend,
            is_yn=prep["is_yn"],
            is_score=prep["is_score"],
            Ks=prep["Ks"],
            mlx_group_size=mlx_group_size,
        )

    @torch.inference_mode()
    def reset(self):
        self.n_events = 0
        self.cal_sum: Optional[torch.Tensor] = None
        self.cal_cnt = 0
        held_h = self.event_runner.reset()
        self.head_runner.reset_state(held_h)

    def close(self):
        pass

    @torch.inference_mode()
    def step(self, x_flat_1: torch.Tensor, x_early_1: Optional[torch.Tensor] = None,
             force_event: Optional[bool] = None, return_full: bool = False):
        x1 = x_flat_1.detach().to(device="cpu", dtype=torch.float32)
        p_gate_1, p_in, live_h = self.head_runner.project_frame_x(x1, x_early_1=x_early_1)

        emit_vec: Optional[torch.Tensor] = None
        if force_event is not None:
            if force_event:
                emit_vec = x1
        else:
            ag = float(p_gate_1[0].item()) >= 0.5
            cal = float(p_gate_1[1].item()) >= 0.5
            if cal:
                self.cal_sum = x1.clone() if self.cal_sum is None else (self.cal_sum + x1)
                self.cal_cnt += 1
            if ag:
                emit_vec = x1
                if self.cal_cnt >= self.caller_stride:
                    self.cal_sum = None
                    self.cal_cnt = 0
            elif cal and self.cal_cnt >= self.caller_stride:
                emit_vec = self.cal_sum / float(self.cal_cnt)
                self.cal_sum = None
                self.cal_cnt = 0
            elif (not cal) and self.cal_cnt > 0:
                emit_vec = self.cal_sum / float(self.cal_cnt)
                self.cal_sum = None
                self.cal_cnt = 0

        fired = emit_vec is not None
        if fired:
            e_l04 = F.linear(emit_vec, self.bridge_w, self.bridge_b).unsqueeze(0)
            h_out = self.event_runner.step_event(e_l04, self.n_events)
            self.head_runner.update_held_h(h_out)
            self.n_events += 1

        ans_lg, rdy_lg, score_cum = self.head_runner.step_head(p_gate_1, p_in, live_h)
        p_ready = torch.softmax(rdy_lg, dim=-1)[:, 1].numpy()

        if return_full:
            probs_list, preds = [], []
            for i in range(self.R):
                k = self.Ks[i]
                if bool(self.is_score[i]):
                    q = torch.sigmoid(score_cum[i, :k - 1])
                    p = coral_level_probs(q).numpy()
                else:
                    p = torch.softmax(ans_lg[i, :k], dim=-1).numpy()
                probs_list.append(p)
                preds.append(int(np.argmax(p)))
            return dict(probs=probs_list, pred=np.asarray(preds, dtype=np.int64), p_ready=p_ready, fired=fired)

        p_yes = torch.softmax(ans_lg[:, :2], dim=-1)[:, 0].numpy()
        return p_yes, p_ready, fired


MacTurboStreamingLiveJev = EdgeTurboStreamingLiveJev
