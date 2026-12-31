"""LiveJev Unified Symmetrical Streaming Architecture:
  Moshi L25+L32 states [T, 2, 4096] (12.5 Hz, z-scored, full-duplex)
  + Optional early acoustic tap x_early = z-scored [L08, L12] [T, 8192] (12.5 Hz, prosody-only)
    -> 2-Channel Learned State-Only Activity Gate: Linear(8192 -> 2) = [agent_word_event, caller_active]
       (natural-prior BCE, fixed 0.5 cut; frozen during continual fine-tuning)
    -> Platonic Linear Bridge (8192 -> 1024): Ridge/Procrustes init into Qwen3 Layer L_start (L04)
    -> Symmetrical Qwen3 Layers L_start..L_end with TaskMoE-LoRA (4 routed LoRA experts, top-2 by question)
       and sliding-window attention (question prefix + last W_ev event tokens; NO call-wide cumsum)
    -> Per-frame Decision & Deferral Head (12.5 Hz) with Dual-Path ProsodyBranch (~4.53M params):
       * Base acoustic projection: pros_proj(x_live[..., :4096]) (L25-anchored, 4096 -> 256 + LN)
       * Optional early acoustic projection (when x_early is provided):
           p_in = p_in + pros_early_alpha * pros_early_proj(x_early)  (8192 -> 256 + LN)
         Gracefully falls back to L25-only whenever x_early is None.
       * Shared-across-all-R-questions causal states computed ONCE per 80 ms frame:
           - pros_gru: causal GRU(256 -> 256)
           - causal caller_active-gated running [mean, max] hold accumulator
       * Fuses [p_gru, p_mean, p_max] (768 -> 256 + GELU + LN) -> question-conditioned FiLM
       * Three zero-initialized, question-gated residual pathways:
           1. pros_out(p_mod) (256 -> 1024) gated by sigmoid(pros_q_gate(qe))  -> residual into hf_eff
           2. pros_yn(p_mod)  (256 -> 2)    gated by sigmoid(pros_yn_gate(qe)) -> residual into direct_yn
           3. pros_sc(p_mod)  (256 -> 1)    gated by sigmoid(pros_sc_gate(qe)) -> residual into CORAL score_proj
       * Frozen Question-Gated FiLM + causal GRU READY/DEFER branch reading unmodified h_ev + x_live + p_gate
    -> StreamingUnifiedLiveJev:
       * Pre-folded per-question top-k LoRA + zero-allocation StaticRingKVCache
       * Exact numerical parity (<1e-4) with forward_call (with and without x_early)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN_REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_REPO = "Qwen/Qwen3-Embedding-0.6B"
PREFIX_FMT = "Question: {q}\nWhat was said:"
CHOICE_PREFIX_FMT = "Question: {q}\nOptions:\n{opts_block}\nWhat was said:"
MAX_SCORE_K = 16


def format_choice_prefix(q: str, options: Sequence[str]) -> str:
    """Option-Aware Choice prefix so Qwen3 L04..L27 attends over every candidate option while reading audio."""
    opts_block = "\n".join(f"{i + 1}. {str(o).strip()}" for i, o in enumerate(options))
    return CHOICE_PREFIX_FMT.format(q=q.strip(), opts_block=opts_block)


def format_question_prefix(
    q: str,
    options: Optional[Sequence[str]] = None,
    q_type: Optional[str] = None,
    *,
    is_yn: bool = False,
    is_score: bool = False,
    answer_type: Optional[str] = None,
) -> str:
    """Format the question prefix cached once before streaming.

    - `yes_no` and `score` questions use `PREFIX_FMT` ("Question: {q}\\nWhat was said:").
    - `choice` questions (`q_type="choice"` or `len(options) > 2` when not `yes_no`/`score`)
      use `format_choice_prefix` ("Question: {q}\\nOptions:\\n1. ...\\nK. ...\\nWhat was said:").
    """
    kind = q_type if q_type is not None else answer_type
    if kind is not None:
        at = str(kind).strip().lower()
        if at == "yes_no":
            is_yn = True
        elif at == "score":
            is_score = True
        elif at == "choice" and options is not None and len(options) >= 2:
            if not (len(options) == 2 and [str(o).strip().lower() for o in options] == ["yes", "no"]):
                return format_choice_prefix(q, options)
    if (not is_yn) and (not is_score) and options is not None and len(options) > 2:
        return format_choice_prefix(q, options)
    return PREFIX_FMT.format(q=q)


def format_hypothesis(question: str, option: str) -> str:
    """Combine a question stem and candidate option into a natural-language hypothesis."""
    return question.split("?")[0] + "? " + option

ProsodyState = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _cache_layer_kv(cache, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


class TaskMoELoRALinear(nn.Module):
    """Question-routed TaskMoE-LoRA wrapper around a frozen Qwen3 Linear layer.
    Supports both training/general routing (_route_weights) and pre-folded per-question
    fast inference (_A_fast_T, _B_fast_T in lm_dtype) that eliminates float32 4D einsums.
    """
    def __init__(self, base: nn.Linear, n_experts: int = 4, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.n_experts = n_experts
        self.rank = rank
        self.scale = alpha / rank
        din, dout = base.in_features, base.out_features
        self.A = nn.Parameter(torch.empty(n_experts, rank, din, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(n_experts, dout, rank, dtype=torch.float32))
        for e in range(n_experts):
            nn.init.kaiming_uniform_(self.A[e], a=math.sqrt(5))
        self._route_weights: Optional[torch.Tensor] = None  # [B, E]
        self._A_fast_T: Optional[torch.Tensor] = None       # [B, din, K_act * r] in lm_dtype
        self._B_fast_T: Optional[torch.Tensor] = None       # [B, K_act * r, dout] in lm_dtype

    @torch.no_grad()
    def prepare_fast_route(self, w_route: torch.Tensor, top_k: int, dtype: torch.dtype):
        """Pre-pack ONLY the active top_k experts per question into contiguous bmm weights in `dtype`."""
        R = w_route.shape[0]
        k = min(int(top_k), self.n_experts)
        vals, idx = torch.topk(w_route.float(), k, dim=-1)  # [R, k]
        A_sel = self.A.float()[idx]  # [R, k, r, din]
        A_flat = A_sel.reshape(R, k * self.rank, -1).transpose(1, 2).contiguous().to(dtype)
        B_sel = self.B.float()[idx] * (vals[:, :, None, None] * self.scale)
        B_flat = B_sel.permute(0, 1, 3, 2).reshape(R, k * self.rank, -1).contiguous().to(dtype)
        self._A_fast_T = A_flat
        self._B_fast_T = B_flat
        self._route_weights = None

    def clear_fast_route(self):
        self._A_fast_T = None
        self._B_fast_T = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x.to(self.base.weight.dtype))
        if self._A_fast_T is not None:
            xm = x.to(self._A_fast_T.dtype)
            h = torch.bmm(xm, self._A_fast_T)
            delta = torch.bmm(h, self._B_fast_T)
            return out + delta.to(out.dtype)
        w = self._route_weights
        if w is None:
            return out
        xf = x.float()
        h = torch.einsum("bld,erd->bler", xf, self.A)
        hw = h * w[:, None, :, None].float()
        delta = torch.einsum("bler,eor->blo", hw, self.B) * self.scale
        return out + delta.to(out.dtype)


class StateActivityGate(nn.Module):
    """100% state-only 2-channel activity & event detector:
      channel 0: agent_word_event (Moshi word completion, natural-prior BCE, cut 0.5)
      channel 1: caller_active    (caller speaking frame, natural-prior BCE, cut 0.5)
    """
    def __init__(self, din: int = 8192, n_channels: int = 2):
        super().__init__()
        self.n_channels = int(n_channels)
        self.proj = nn.Linear(din, self.n_channels)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        out = self.proj(x_flat.float())
        return out.squeeze(-1) if self.n_channels == 1 else out


StateEventGate = StateActivityGate


def extract_unified_events(x_flat: torch.Tensor, gate_logits: torch.Tensor,
                           caller_stride: int = 4, cut: float = 0.5) -> Tuple[np.ndarray, torch.Tensor]:
    """Strictly causal unified event extractor (identical to StreamingUnifiedLiveJev.step!)."""
    T = x_flat.shape[0]
    probs = torch.sigmoid(gate_logits.float())
    if probs.ndim == 1:
        ag_flags = (probs >= cut).detach().cpu().numpy()
        cal_flags = np.zeros(T, dtype=bool)
    else:
        p_np = probs.detach().cpu().numpy()
        ag_flags = p_np[:, 0] >= cut
        cal_flags = p_np[:, 1] >= cut

    ev_frames: List[int] = []
    ev_vecs: List[torch.Tensor] = []
    cal_sum: Optional[torch.Tensor] = None
    cal_cnt = 0

    for t in range(T):
        ag = bool(ag_flags[t])
        cal = bool(cal_flags[t])
        xt = x_flat[t].float()
        if cal:
            cal_sum = xt.clone() if cal_sum is None else (cal_sum + xt)
            cal_cnt += 1
        emit: Optional[torch.Tensor] = None
        if ag:
            emit = xt
            if cal_cnt >= caller_stride:
                cal_sum = None
                cal_cnt = 0
        elif cal and cal_cnt >= caller_stride:
            emit = cal_sum / float(cal_cnt)
            cal_sum = None
            cal_cnt = 0
        elif (not cal) and cal_cnt > 0:
            emit = cal_sum / float(cal_cnt)
            cal_sum = None
            cal_cnt = 0
        if emit is not None:
            ev_frames.append(t)
            ev_vecs.append(emit)

    if ev_vecs:
        return np.asarray(ev_frames, dtype=np.int64), torch.stack(ev_vecs, dim=0)
    return np.zeros((0,), dtype=np.int64), x_flat.new_zeros((0, x_flat.shape[1]), dtype=torch.float32)


class PlatonicBridge(nn.Module):
    """Linear state-to-Qwen3-L04 bridge initialized from closed-form Ridge/Procrustes fit."""
    def __init__(self, din: int = 8192, dout: int = 1024):
        super().__init__()
        self.linear = nn.Linear(din, dout)
        self.register_buffer("W0", torch.zeros(dout, din))
        self.register_buffer("b0", torch.zeros(dout))
        self.register_buffer("anchored", torch.tensor(False))

    @torch.no_grad()
    def set_platonic_init(self, mu_x: np.ndarray, mu_y: np.ndarray, W: np.ndarray):
        Wt = torch.from_numpy(W.T.copy()).float()
        b = torch.from_numpy((mu_y - mu_x @ W).reshape(-1).copy()).float()
        self.linear.weight.copy_(Wt)
        self.linear.bias.copy_(b)
        self.W0.copy_(Wt)
        self.b0.copy_(b)
        self.anchored.fill_(True)

    def anchor_loss(self) -> torch.Tensor:
        if not bool(self.anchored):
            return self.linear.weight.new_zeros(())
        return F.mse_loss(self.linear.weight, self.W0) + F.mse_loss(self.linear.bias, self.b0)

    def forward(self, x_flat: torch.Tensor) -> torch.Tensor:
        return self.linear(x_flat.float())


def coral_level_probs(cum_probs: torch.Tensor) -> torch.Tensor:
    """Convert CORAL cumulative probabilities q_k = P(y > k) [..., K-1] -> level probabilities [..., K]."""
    q = cum_probs.clamp(0.0, 1.0)
    p0 = 1.0 - q[..., :1]
    if q.shape[-1] > 1:
        mid = (q[..., :-1] - q[..., 1:]).clamp(min=0.0)
        p = torch.cat([p0, mid, q[..., -1:]], dim=-1)
    else:
        p = torch.cat([p0, q[..., -1:]], dim=-1)
    return p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class DecisionDeferralHead(nn.Module):
    """Per-frame (12.5 Hz) multi-primitive decision + READY/DEFER head with Dual-Path ProsodyBranch.
    Supports all three primitives cleanly from Qwen3 semantic state h_ev + causal vocal prosody:
      1. yes_no (K=2): normalized semantic cosine + direct_yn + gated pros_yn direct residual
      2. choice (K>2): normalized semantic cosine against arbitrary K option/hypothesis embeddings
      3. score  (is_score=True, K<=16): CORAL ordinal scalar + gated pros_sc direct residual
      4. READY/DEFER: Question-Gated FiLM + causal GRU reading unmodified h_ev + x_live + p_gate
    """
    def __init__(self, lm_dim: int = 1024, state_dim: int = 8192, q_dim: int = 1024,
                 d_model: int = 256, pros_dim: int = 256, pros_in_dim: int = 4096,
                 pros_early_dim: int = 8192, drop: float = 0.15):
        super().__init__()
        self.pros_dim = int(pros_dim)
        self.pros_in_dim = int(pros_in_dim)
        self.pros_early_dim = int(pros_early_dim)

        # Direct residual semantic answer head in Qwen3's 1024-dim embedding space
        self.ans_ln = nn.LayerNorm(lm_dim)
        self.ans_fc1 = nn.Linear(lm_dim, d_model)
        self.ans_fc2 = nn.Linear(d_model, lm_dim)
        nn.init.zeros_(self.ans_fc2.weight); nn.init.zeros_(self.ans_fc2.bias)
        self.opt_fc1 = nn.Linear(2 * q_dim, d_model)
        self.opt_fc2 = nn.Linear(d_model, q_dim)
        nn.init.zeros_(self.opt_fc2.weight); nn.init.zeros_(self.opt_fc2.bias)
        self.direct_yn = nn.Linear(lm_dim, 2)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        # CORAL ordinal score path
        self.score_proj = nn.Linear(lm_dim, 1)
        self.score_cuts = nn.Sequential(nn.Linear(q_dim, 128), nn.GELU(), nn.Linear(128, MAX_SCORE_K - 1))

        # Dual-Path ProsodyBranch (~4.53M params at pros_dim=256):
        # - Base path reads L25 (first pros_in_dim=4096 dims of z-scored [L25, L32])
        # - Optional early path (when x_early=[z08, z12] is provided) adds pros_early_alpha * pros_early_proj(x_early)
        # - Computed ONCE per 80 ms frame across all R questions.
        self.pros_proj = nn.Sequential(nn.Linear(self.pros_in_dim, self.pros_dim), nn.LayerNorm(self.pros_dim))
        self.pros_early_proj = nn.Sequential(nn.Linear(self.pros_early_dim, self.pros_dim), nn.LayerNorm(self.pros_dim))
        self.pros_early_alpha = nn.Parameter(torch.tensor(1.0))
        self.pros_gru = nn.GRU(self.pros_dim, self.pros_dim, batch_first=True)
        self.pros_fuse = nn.Sequential(
            nn.Linear(3 * self.pros_dim, self.pros_dim),
            nn.GELU(),
            nn.LayerNorm(self.pros_dim),
        )
        self.pros_film = nn.Linear(q_dim, 2 * self.pros_dim)
        nn.init.zeros_(self.pros_film.weight); nn.init.zeros_(self.pros_film.bias)

        # Pathway 1: semantic residual into hf_eff
        self.pros_out = nn.Linear(self.pros_dim, lm_dim)
        nn.init.zeros_(self.pros_out.weight); nn.init.zeros_(self.pros_out.bias)
        self.pros_q_gate = nn.Linear(q_dim, 1)
        nn.init.zeros_(self.pros_q_gate.weight); nn.init.constant_(self.pros_q_gate.bias, -1.0)

        # Pathway 2: direct additive residual into yes_no logits
        self.pros_yn = nn.Linear(self.pros_dim, 2)
        nn.init.zeros_(self.pros_yn.weight); nn.init.zeros_(self.pros_yn.bias)
        self.pros_yn_gate = nn.Linear(q_dim, 1)
        nn.init.zeros_(self.pros_yn_gate.weight); nn.init.constant_(self.pros_yn_gate.bias, -1.0)

        # Pathway 3: direct additive scalar residual into CORAL score_proj
        self.pros_sc = nn.Linear(self.pros_dim, 1)
        nn.init.zeros_(self.pros_sc.weight); nn.init.zeros_(self.pros_sc.bias)
        self.pros_sc_gate = nn.Linear(q_dim, 1)
        nn.init.zeros_(self.pros_sc_gate.weight); nn.init.constant_(self.pros_sc_gate.bias, -1.0)

        # Temporal READY/DEFER path (reads full 8192-d x_live + unmodified hf + p_gate)
        self.lm_proj = nn.Sequential(nn.Linear(lm_dim, d_model), nn.LayerNorm(d_model))
        self.live_proj = nn.Sequential(nn.Linear(state_dim, d_model), nn.LayerNorm(d_model))
        self.gate_proj = nn.Sequential(nn.Linear(2, d_model), nn.LayerNorm(d_model))
        self.fuse_ln = nn.LayerNorm(d_model)
        self.ready_film_in = nn.Linear(q_dim, 2 * d_model)
        nn.init.zeros_(self.ready_film_in.weight); nn.init.zeros_(self.ready_film_in.bias)
        self.drop = nn.Dropout(drop)
        self.gru = nn.GRU(d_model, d_model, batch_first=True)
        self.ready_ln = nn.LayerNorm(d_model)
        self.ready_film_out = nn.Linear(q_dim, 2 * d_model)
        nn.init.zeros_(self.ready_film_out.weight); nn.init.zeros_(self.ready_film_out.bias)
        self.ready_h = nn.Linear(d_model, 128)
        self.ready_q = nn.Linear(q_dim, 128)
        self.ready_s = nn.Linear(d_model, 128)
        self.ready_h2 = nn.Linear(128, 128)
        self.ready_out = nn.Linear(128, 2)

    def ready_parameters(self):
        mods = (self.lm_proj, self.live_proj, self.gate_proj, self.fuse_ln, self.ready_film_in,
                self.gru, self.ready_ln, self.ready_film_out, self.ready_h, self.ready_q,
                self.ready_s, self.ready_h2, self.ready_out)
        return [p for mod in mods for p in mod.parameters()]

    def prosody_parameters(self):
        mods = (
            self.pros_proj, self.pros_early_proj, self.pros_gru, self.pros_fuse, self.pros_film,
            self.pros_out, self.pros_q_gate,
            self.pros_yn, self.pros_yn_gate,
            self.pros_sc, self.pros_sc_gate,
        )
        return [p for mod in mods for p in mod.parameters()] + [self.pros_early_alpha]

    def answer_parameters(self):
        mods = (self.ans_ln, self.ans_fc1, self.ans_fc2, self.opt_fc1, self.opt_fc2,
                self.direct_yn, self.score_proj, self.score_cuts)
        return [p for mod in mods for p in mod.parameters()] + [self.logit_scale]

    def coral_cum_logits(self, hf_eff: torch.Tensor, qe: torch.Tensor,
                         pros_sc_delta: Optional[torch.Tensor] = None) -> torch.Tensor:
        s_sem = self.score_proj(self.ans_ln(hf_eff))  # [R, T, 1]
        s_eff = s_sem if pros_sc_delta is None else (s_sem + pros_sc_delta)
        raw = self.score_cuts(qe.float())             # [R, C]
        c0 = raw[:, :1]
        deltas = F.softplus(raw[:, 1:]) + 0.05
        cuts = torch.cat([c0, c0 + torch.cumsum(deltas, dim=-1)], dim=-1)
        return s_eff - cuts[:, None, :]

    def _prosody_accum(
        self,
        p_in: torch.Tensor,
        w_cal: torch.Tensor,
        acc_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Strictly causal caller_active-gated running [mean, max] over projected acoustic frames.
        - Running mean: eff_decay = 1.0 - 0.04 * w_t -> zero decay on silence (w_t=0),
          0.96 decay during active speech (w_t=1) so multi-turn calls adapt to the current turn.
        - Running max: updates max(run_max * 0.985, p_in_t) ONLY when w_t >= 0.35 (initializing
          to p_in_t on the first active frame), and holds exact state during silence / agent speech.
        """
        B_p, T, D = p_in.shape
        if acc_state is None:
            run_sum = p_in.new_zeros((B_p, D))
            run_w = p_in.new_zeros((B_p, 1))
            run_max = p_in.new_zeros((B_p, D))
            has_max = p_in.new_zeros((B_p, 1))
        else:
            run_sum, run_w, run_max, has_max = acc_state

        if T == 1:
            p0 = p_in[:, 0, :]
            w0 = w_cal[:, 0, :]
            eff_decay = 1.0 - 0.04 * w0
            run_sum = eff_decay * run_sum + w0 * p0
            run_w = eff_decay * run_w + w0
            p_mean = (run_sum / run_w.clamp(min=1e-4)).unsqueeze(1)
            active = w0 >= 0.35
            cand_max = torch.where(has_max > 0.5, torch.maximum(run_max * 0.985, p0), p0)
            run_max = torch.where(active, cand_max, run_max)
            has_max = torch.where(active, torch.ones_like(has_max), has_max)
            p_max = run_max.unsqueeze(1)
            return p_mean, p_max, (run_sum, run_w, run_max, has_max)

        means = []
        maxs = []
        ones_hm = torch.ones_like(has_max)
        for t in range(T):
            pt = p_in[:, t, :]
            wt = w_cal[:, t, :]
            eff_decay = 1.0 - 0.04 * wt
            run_sum = eff_decay * run_sum + wt * pt
            run_w = eff_decay * run_w + wt
            means.append(run_sum / run_w.clamp(min=1e-4))
            active = wt >= 0.35
            cand_max = torch.where(has_max > 0.5, torch.maximum(run_max * 0.985, pt), pt)
            run_max = torch.where(active, cand_max, run_max)
            has_max = torch.where(active, ones_hm, has_max)
            maxs.append(run_max)
        return torch.stack(means, dim=1), torch.stack(maxs, dim=1), (run_sum, run_w, run_max, has_max)

    def forward(self, h_ev: torch.Tensor, x_live: torch.Tensor, qe: torch.Tensor, oe: torch.Tensor, om: torch.Tensor,
                gru_state: Optional[torch.Tensor] = None,
                is_yn: Optional[torch.Tensor] = None,
                return_score: bool = False,
                p_gate: Optional[torch.Tensor] = None,
                pros_state: Optional[ProsodyState] = None,
                return_pros_state: bool = False,
                shared_x: bool = True,
                x_early: Optional[torch.Tensor] = None):
        """h_ev: [R, T, 1024], x_live: [R, T, 8192] (or shared [1, T, 8192]), qe: [R, 1024],
        optional x_early: [T, 8192] or [1, T, 8192] or [R, T, 8192] (z-scored [L08, L12])."""
        hf = h_ev.float()
        R, T, _ = hf.shape
        K = oe.shape[1]

        if p_gate is None:
            pg = torch.zeros(1 if shared_x else R, T, 2, device=hf.device, dtype=torch.float32)
        else:
            pg = p_gate[0:1].float() if shared_x else p_gate.float()

        # 0. Dual-Path Causal ProsodyBranch (computed ONCE per frame when shared_x=True)
        x_l25 = x_live[0:1, :, :self.pros_in_dim].float() if shared_x else x_live[..., :self.pros_in_dim].float()
        p_in = self.pros_proj(x_l25)  # [B_p, T, pros_dim]
        if x_early is not None:
            if x_early.ndim == 2:
                xe = x_early[None].to(device=hf.device, dtype=torch.float32)
            elif shared_x:
                xe = x_early[0:1].to(device=hf.device, dtype=torch.float32)
            else:
                xe = x_early.to(device=hf.device, dtype=torch.float32)
            p_in = p_in + self.pros_early_alpha * self.pros_early_proj(xe)

        if pros_state is None:
            h_gru_in = None
            acc_in = None
        else:
            h_gru_in = pros_state[0]
            acc_in = (pros_state[1], pros_state[2], pros_state[3], pros_state[4])

        if p_in.is_cuda and torch.is_grad_enabled():
            with torch.backends.cudnn.flags(enabled=False):
                p_gru, new_h_gru = self.pros_gru(p_in, h_gru_in)
        else:
            p_gru, new_h_gru = self.pros_gru(p_in, h_gru_in)

        w_cal = pg[..., 1:2].clamp(0.0, 1.0)
        p_mean, p_max, new_acc = self._prosody_accum(p_in, w_cal, acc_in)
        new_pros_state: ProsodyState = (new_h_gru, new_acc[0], new_acc[1], new_acc[2], new_acc[3])

        p_fused = self.pros_fuse(torch.cat([p_gru, p_mean, p_max], dim=-1))
        qf = qe.float()
        gp, bp = self.pros_film(qf).chunk(2, dim=-1)
        p_mod = self.drop(p_fused * (1.0 + gp[:, None, :]) + bp[:, None, :])

        # Pathway 1: semantic residual into hf_eff
        g_pros = torch.sigmoid(self.pros_q_gate(qf))[:, None, :]
        hf_eff = hf + g_pros * self.pros_out(p_mod)

        # 1. Semantic + Prosodic answer logits (yes_no & choice)
        h_norm = self.ans_ln(hf_eff)
        u_raw = hf_eff + self.ans_fc2(self.drop(F.gelu(self.ans_fc1(h_norm))))
        v_raw = oe[..., 1024:].float() + self.opt_fc2(F.gelu(self.opt_fc1(oe.float())))
        u = F.normalize(u_raw, dim=-1)
        v = F.normalize(v_raw, dim=-1)
        ans_logits = torch.einsum("rtd,rkd->rtk", u, v) * self.logit_scale.exp().clamp(max=50.0)

        # Pathway 2: direct additive yes_no logits residual
        if K >= 2:
            if is_yn is None:
                if K == 2:
                    g_yn = torch.sigmoid(self.pros_yn_gate(qf))[:, None, :]
                    ans_logits = ans_logits + self.direct_yn(h_norm) + g_yn * self.pros_yn(p_mod)
            else:
                yn_m = is_yn.to(device=hf.device, dtype=torch.bool)
                if yn_m.any():
                    g_yn = torch.sigmoid(self.pros_yn_gate(qf))[:, None, :]
                    dyn = self.direct_yn(h_norm) + g_yn * self.pros_yn(p_mod)
                    add = torch.zeros_like(ans_logits)
                    add[:, :, :2] = dyn * yn_m[:, None, None].float()
                    ans_logits = ans_logits + add
        ans_logits = ans_logits.masked_fill(~om[:, None, :], -1e4)

        # 2. Temporal READY/DEFER logits: reads unmodified hf + full 8192-d x_live + p_gate
        lm_h = self.lm_proj(hf)
        if shared_x:
            live_h = self.live_proj(x_live[0:1].float()).expand(R, T, -1)
        else:
            live_h = self.live_proj(x_live.float())
        gate_h = self.gate_proj(pg)
        if shared_x:
            gate_h = gate_h.expand(R, T, -1)
        fused = self.fuse_ln(lm_h + live_h + gate_h)
        gi, bi = self.ready_film_in(qf).chunk(2, dim=-1)
        inp = self.drop(fused * (1.0 + gi[:, None, :]) + bi[:, None, :])
        if inp.is_cuda and torch.is_grad_enabled():
            with torch.backends.cudnn.flags(enabled=False):
                z, new_state = self.gru(inp, gru_state)
        else:
            z, new_state = self.gru(inp, gru_state)
        z = self.drop(z)
        go, bo = self.ready_film_out(qf).chunk(2, dim=-1)
        z_mod = self.ready_ln(z) * (1.0 + go[:, None, :]) + bo[:, None, :]
        live_mod = (live_h + gate_h) * (1.0 + go[:, None, :])
        rh = F.gelu(self.ready_h(z_mod) + self.ready_q(qf)[:, None, :] + self.ready_s(live_mod))
        rh = rh + F.gelu(self.ready_h2(rh))
        ready_logits = self.ready_out(rh)

        if return_score:
            g_sc = torch.sigmoid(self.pros_sc_gate(qf))[:, None, :]
            pros_sc_delta = g_sc * self.pros_sc(p_mod)
            score_cum = self.coral_cum_logits(hf_eff, qf, pros_sc_delta=pros_sc_delta)
            if return_pros_state:
                return ans_logits, ready_logits, score_cum, new_state, new_pros_state
            return ans_logits, ready_logits, score_cum, new_state
        if return_pros_state:
            return ans_logits, ready_logits, new_state, new_pros_state
        return ans_logits, ready_logits, new_state


def build_sliding_prefix_mask(Lq: int, W: int, w_ev: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    L = Lq + W
    mask = torch.full((L, L), float("-inf"), device=device, dtype=dtype)
    idx = torch.arange(L, device=device)
    causal = idx[None, :] <= idx[:, None]
    is_ev_row = idx[:, None] >= Lq
    is_ev_col = idx[None, :] >= Lq
    within_win = (idx[:, None] - idx[None, :]) < w_ev
    allowed = causal & (~(is_ev_row & is_ev_col) | within_win)
    mask = mask.masked_fill(allowed, 0.0)
    return mask[None, None]


class StaticRingKVCache:
    """Zero-allocation static ring-buffer KV cache for StreamingUnifiedLiveJev.
    Slots [0 : Lq_max] hold immutable question prefixes; slots [Lq_max : Lq_max + w_ev]
    are a fixed circular buffer of the last w_ev event tokens.
    """
    def __init__(self, k_bufs: List[torch.Tensor], v_bufs: List[torch.Tensor], lq_max: int, w_ev: int):
        self.k_bufs = k_bufs
        self.v_bufs = v_bufs
        self.lq_max = int(lq_max)
        self.w_ev = int(w_ev)
        self.slot_idx = torch.zeros(1, dtype=torch.long, device=k_bufs[0].device)

    def set_slot(self, slot: int):
        self.slot_idx.fill_(int(slot))

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        self.k_bufs[layer_idx].index_copy_(2, self.slot_idx, key_states)
        self.v_bufs[layer_idx].index_copy_(2, self.slot_idx, value_states)
        return self.k_bufs[layer_idx], self.v_bufs[layer_idx]


class UnifiedLiveJev(nn.Module):
    """Unified, symmetrical, state-only LiveJev model (both caller & agent sides, with Dual-Path ProsodyBranch)."""
    def __init__(self, qwen_model: nn.Module, start_layer: int = 4, end_layer: int = 28,
                 n_experts: int = 4, top_k: int = 2, lora_rank: int = 8, lora_alpha: float = 16.0,
                 w_ev: int = 24, drop: float = 0.15, gate_channels: int = 2, caller_stride: int = 4,
                 pros_dim: int = 256, pros_in_dim: int = 4096, pros_early_dim: int = 8192):
        super().__init__()
        self.start_layer = int(start_layer)
        self.end_layer = int(end_layer)
        self.n_experts = int(n_experts)
        self.top_k = int(top_k)
        self.w_ev = int(w_ev)
        self.gate_channels = int(gate_channels)
        self.caller_stride = int(caller_stride)
        self.pros_dim = int(pros_dim)
        self.pros_in_dim = int(pros_in_dim)
        self.pros_early_dim = int(pros_early_dim)
        self.qwen = qwen_model
        for p in self.qwen.parameters():
            p.requires_grad_(False)
        self.lora_modules: List[TaskMoELoRALinear] = []
        targets = ("q_proj", "v_proj", "o_proj")
        for layer in self.qwen.layers[self.start_layer:self.end_layer]:
            for mod in list(layer.modules()):
                for nm, ch in list(mod.named_children()):
                    if nm in targets and isinstance(ch, (nn.Linear, TaskMoELoRALinear)):
                        base_lin = ch.base if isinstance(ch, TaskMoELoRALinear) else ch
                        wrapped = TaskMoELoRALinear(base_lin, n_experts=n_experts, rank=lora_rank, alpha=lora_alpha)
                        setattr(mod, nm, wrapped)
                        self.lora_modules.append(wrapped)
        self.out_norm = self.qwen.norm if self.end_layer == len(self.qwen.layers) else nn.LayerNorm(1024)
        self.router = nn.Linear(1024, n_experts)
        self.event_gate = StateActivityGate(8192, n_channels=self.gate_channels)
        self.bridge = PlatonicBridge(8192, 1024)
        self.head = DecisionDeferralHead(
            1024, 8192, 1024, d_model=256, pros_dim=self.pros_dim,
            pros_in_dim=self.pros_in_dim, pros_early_dim=self.pros_early_dim, drop=drop,
        )

    def trainable_param_groups(self, lr_head: float = 3e-4, lr_lora: float = 1.5e-4, lr_bridge: float = 5e-5):
        head_p = list(self.head.parameters()) + list(self.router.parameters())
        if self.end_layer != len(self.qwen.layers):
            head_p += list(self.out_norm.parameters())
        lora_p = [p for m in self.lora_modules for p in (m.A, m.B)]
        bridge_p = list(self.bridge.parameters())
        return [
            dict(params=head_p, lr=lr_head),
            dict(params=lora_p, lr=lr_lora),
            dict(params=bridge_p, lr=lr_bridge),
        ]

    def freeze_ready_and_gate(self):
        """Freeze event_gate (16K) and READY/DEFER branch (4.02M) parameters."""
        for p in self.event_gate.parameters():
            p.requires_grad_(False)
        for p in self.head.ready_parameters():
            p.requires_grad_(False)
        self.event_gate.eval()

    def prosody_trainable_param_groups(self, lr_pros: float = 6e-4, lr_ans: float = 2e-4,
                                       lr_lora: float = 8e-5, lr_bridge: float = 2.5e-5):
        """Trainable parameter groups with event_gate and READY/DEFER branch frozen."""
        self.freeze_ready_and_gate()
        pros_p = self.head.prosody_parameters()
        ans_p = self.head.answer_parameters() + list(self.router.parameters())
        if self.end_layer != len(self.qwen.layers):
            ans_p += list(self.out_norm.parameters())
        lora_p = [p for m in self.lora_modules for p in (m.A, m.B)]
        bridge_p = list(self.bridge.parameters())
        for grp in (pros_p, ans_p, lora_p, bridge_p):
            for p in grp:
                p.requires_grad_(True)
        return [
            dict(params=pros_p, lr=lr_pros),
            dict(params=ans_p, lr=lr_ans),
            dict(params=lora_p, lr=lr_lora),
            dict(params=bridge_p, lr=lr_bridge),
        ]

    def route_questions(self, qe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(qe.float())
        probs = F.softmax(logits, dim=-1)
        vals, idx = probs.topk(self.top_k, dim=-1)
        vals = vals / vals.sum(-1, keepdim=True).clamp(min=1e-8)
        w = torch.zeros_like(probs).scatter_(-1, idx, vals)
        f = torch.stack([(idx == e).float().sum() for e in range(self.n_experts)]) / max(1, idx.numel())
        lb = self.n_experts * (f * probs.mean(0)).sum()
        return w, lb

    def _set_route(self, w: Optional[torch.Tensor]):
        for m in self.lora_modules:
            m.clear_fast_route()
            m._route_weights = w

    def _prepare_fast_route(self, w: torch.Tensor, dtype: torch.dtype):
        for m in self.lora_modules:
            m.prepare_fast_route(w, self.top_k, dtype)

    def _clear_fast_route(self):
        for m in self.lora_modules:
            m.clear_fast_route()

    @torch.no_grad()
    def encode_question_prefix(self, q_ids: List[int], device: torch.device) -> torch.Tensor:
        self._set_route(None)
        x = torch.tensor([q_ids], dtype=torch.long, device=device)
        h = self.qwen.embed_tokens(x)
        L = h.shape[1]
        pos_ids = torch.arange(L, device=device).unsqueeze(0)
        pos_emb = self.qwen.rotary_emb(h, pos_ids)
        cmask = torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=h.dtype), diagonal=1)[None, None]
        for layer in self.qwen.layers[:self.start_layer]:
            out = layer(h, attention_mask=cmask, position_ids=pos_ids, position_embeddings=pos_emb)
            h = out[0] if isinstance(out, tuple) else out
        return h[0].detach()

    @torch.no_grad()
    def encode_question_text_prefix(
        self,
        tok,
        q: str,
        device: torch.device,
        options: Optional[Sequence[str]] = None,
        q_type: Optional[str] = None,
    ) -> torch.Tensor:
        """Format a question prefix (Option-Aware for choice, standard for yes_no/score) and encode layers 0..L_start."""
        prefix_text = format_question_prefix(q, options=options, q_type=q_type)
        ids = tok(prefix_text, add_special_tokens=False).input_ids
        return self.encode_question_prefix(ids, device)

    @torch.no_grad()
    def embed_texts_qwen(self, texts: List[str], tok, device: torch.device, batch_size: int = 64, max_length: int = 128) -> Dict[str, np.ndarray]:
        self._set_route(None)
        old_side = tok.padding_side
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        out_map: Dict[str, np.ndarray] = {}
        try:
            for i0 in range(0, len(texts), batch_size):
                chunk = texts[i0:i0 + batch_size]
                enc = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
                res = self.qwen(**enc)
                h = res.last_hidden_state[:, -1, :].float()
                h = F.normalize(h, p=2, dim=-1).cpu().numpy()
                for t, v in zip(chunk, h):
                    out_map[t] = v.astype(np.float32)
        finally:
            tok.padding_side = old_side
        return out_map

    def run_events_parallel(self, q_prefixes: List[torch.Tensor], ev_states_l04: torch.Tensor,
                            qe: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        R = len(q_prefixes)
        W = ev_states_l04.shape[0]
        device = ev_states_l04.device
        lm_dtype = self.qwen.embed_tokens.weight.dtype
        w_route, lb = self.route_questions(qe)
        Lqs = [p.shape[0] for p in q_prefixes]
        Lmax = max(Lqs) + W
        h = torch.zeros(R, Lmax, 1024, device=device, dtype=lm_dtype)
        pos_ids = torch.zeros(R, Lmax, device=device, dtype=torch.long)
        mask = torch.full((R, 1, Lmax, Lmax), float("-inf"), device=device, dtype=lm_dtype)
        ev_cast = ev_states_l04.to(lm_dtype)
        for i, (qp, Lq) in enumerate(zip(q_prefixes, Lqs)):
            Li = Lq + W
            h[i, :Lq] = qp.to(lm_dtype)
            if W > 0:
                h[i, Lq:Li] = ev_cast
            pos_ids[i, :Li] = torch.arange(Li, device=device)
            mask[i, 0, :Li, :Li] = build_sliding_prefix_mask(Lq, W, self.w_ev, device, lm_dtype)[0, 0]
            if Li < Lmax:
                mask[i, 0, Li:, 0] = 0.0
        pos_emb = self.qwen.rotary_emb(h, pos_ids)
        self._set_route(w_route)
        try:
            for layer in self.qwen.layers[self.start_layer:self.end_layer]:
                out = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out[0] if isinstance(out, tuple) else out
        finally:
            self._set_route(None)
        h = self.out_norm(h)
        return [h[i, :Lq + W].float() for i, Lq in enumerate(Lqs)], lb

    @torch.no_grad()
    def extract_events(self, x_flat: torch.Tensor) -> Tuple[np.ndarray, torch.Tensor]:
        g_lg = self.event_gate(x_flat)
        return extract_unified_events(x_flat, g_lg, caller_stride=self.caller_stride, cut=0.5)

    def freeze_backbone_for_ready(self):
        for p in self.parameters():
            p.requires_grad_(False)
        for p in self.head.ready_parameters():
            p.requires_grad_(True)

    @torch.no_grad()
    def gate_probs(self, x_flat: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.event_gate(x_flat).float())
        if g.ndim == 1:
            return torch.stack([g, torch.zeros_like(g)], dim=-1)
        return g

    def forward_call(self, x_flat: torch.Tensor, ev_frames: np.ndarray,
                     q_prefixes: List[torch.Tensor], qe: torch.Tensor, oe: torch.Tensor, om: torch.Tensor,
                     ev_vecs: Optional[torch.Tensor] = None,
                     is_yn: Optional[torch.Tensor] = None,
                     return_score: bool = False,
                     frozen_backbone: bool = False,
                     x_early: Optional[torch.Tensor] = None):
        """Full causal forward over ONE call/clip of length T for R questions.
        x_flat: [T, 8192] = z-scored [L25, L32]; optional x_early: [T, 8192] (or [1, T, 8192]) = z-scored [L08, L12].
        """
        T = x_flat.shape[0]
        R = len(q_prefixes)
        device = x_flat.device
        p_gate_1 = self.gate_probs(x_flat)  # [T, 2]
        if frozen_backbone:
            with torch.no_grad():
                if len(ev_frames) > 0:
                    src = ev_vecs.to(device) if ev_vecs is not None else x_flat[torch.as_tensor(ev_frames, dtype=torch.long, device=device)]
                    ev_l04 = self.bridge(src)
                else:
                    ev_l04 = x_flat.new_zeros((0, 1024))
                h_outs, lb = self.run_events_parallel(q_prefixes, ev_l04, qe)
                k_idx = np.searchsorted(ev_frames, np.arange(T), side="right")
                k_t = torch.from_numpy(k_idx).to(device)
                h_ev = torch.stack([ho[qp.shape[0] - 1 + k_t] for qp, ho in zip(q_prefixes, h_outs)], dim=0).detach()
        else:
            if len(ev_frames) > 0:
                src = ev_vecs.to(device) if ev_vecs is not None else x_flat[torch.as_tensor(ev_frames, dtype=torch.long, device=device)]
                ev_l04 = self.bridge(src)
            else:
                ev_l04 = x_flat.new_zeros((0, 1024))
            h_outs, lb = self.run_events_parallel(q_prefixes, ev_l04, qe)
            k_idx = np.searchsorted(ev_frames, np.arange(T), side="right")
            k_t = torch.from_numpy(k_idx).to(device)
            h_ev = torch.stack([ho[qp.shape[0] - 1 + k_t] for qp, ho in zip(q_prefixes, h_outs)], dim=0)
        x_live = x_flat[None].expand(R, T, -1)
        p_gate = p_gate_1[None].expand(R, T, -1)
        if return_score:
            ans_lg, rdy_lg, score_cum, _ = self.head(
                h_ev, x_live, qe, oe, om, is_yn=is_yn, return_score=True,
                p_gate=p_gate, shared_x=True, x_early=x_early,
            )
            return ans_lg, rdy_lg, score_cum, lb
        ans_lg, rdy_lg, _ = self.head(
            h_ev, x_live, qe, oe, om, is_yn=is_yn, return_score=False,
            p_gate=p_gate, shared_x=True, x_early=x_early,
        )
        return ans_lg, rdy_lg, lb

    def save_delta_state(self) -> Dict[str, torch.Tensor]:
        sd = {}
        for prefix, mod in (("event_gate.", self.event_gate), ("bridge.", self.bridge),
                            ("router.", self.router), ("head.", self.head)):
            for k, v in mod.state_dict().items():
                sd[prefix + k] = v.detach().cpu().contiguous()
        if self.end_layer != len(self.qwen.layers):
            for k, v in self.out_norm.state_dict().items():
                sd["out_norm." + k] = v.detach().cpu().contiguous()
        for idx, m in enumerate(self.lora_modules):
            sd[f"lora.{idx}.A"] = m.A.detach().cpu().contiguous()
            sd[f"lora.{idx}.B"] = m.B.detach().cpu().contiguous()
        return sd

    def load_delta_state(self, sd: Dict[str, torch.Tensor], strict: bool = True, reset_prosody: bool = False):
        """Load delta state cleanly into LiveJev."""
        def sub(prefix):
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        eg = sub("event_gate.")
        if strict:
            self.event_gate.load_state_dict(eg, strict=True)
        elif "proj.weight" in eg:
            w = eg["proj.weight"]; b = eg["proj.bias"]
            if w.shape == self.event_gate.proj.weight.shape:
                self.event_gate.load_state_dict(eg, strict=True)
            else:
                with torch.no_grad():
                    nc = min(w.shape[0], self.event_gate.proj.weight.shape[0])
                    self.event_gate.proj.weight[:nc].copy_(w[:nc].to(self.event_gate.proj.weight.device))
                    self.event_gate.proj.bias[:nc].copy_(b[:nc].to(self.event_gate.proj.bias.device))

        self.bridge.load_state_dict(sub("bridge."), strict=True)
        self.router.load_state_dict(sub("router."), strict=True)

        head_sd = sub("head.")
        drop_pros = bool(reset_prosody)
        if not strict and not drop_pros:
            cur_sd = self.head.state_dict()
            for k, v in head_sd.items():
                if k.startswith("pros_") and (k not in cur_sd or tuple(v.shape) != tuple(cur_sd[k].shape)):
                    drop_pros = True
                    break
        if drop_pros:
            head_sd = {k: v for k, v in head_sd.items() if not k.startswith("pros_")}

        res = self.head.load_state_dict(head_sd, strict=(strict and not drop_pros))
        if not strict or drop_pros:
            unexpected = list(res.unexpected_keys)
            non_pros_missing = [k for k in res.missing_keys if not k.startswith("pros_")]
            assert not unexpected, f"Unexpected keys in head warm-start: {unexpected}"
            assert not non_pros_missing, f"Non-prosody missing keys in head warm-start: {non_pros_missing}"

        if self.end_layer != len(self.qwen.layers) and sub("out_norm."):
            self.out_norm.load_state_dict(sub("out_norm."), strict=True)
        for idx, m in enumerate(self.lora_modules):
            m.A.data.copy_(sd[f"lora.{idx}.A"].to(m.A.device))
            m.B.data.copy_(sd[f"lora.{idx}.B"].to(m.B.device))

    def count_delta_params(self) -> Dict[str, int]:
        """Return exact trainable parameter breakdown of the delta checkpoint (excluding frozen Qwen3 & buffers)."""
        ev_p = sum(p.numel() for p in self.event_gate.parameters())
        br_p = sum(p.numel() for p in self.bridge.parameters())
        rt_p = sum(p.numel() for p in self.router.parameters())
        lr_p = sum(p.numel() for m in self.lora_modules for p in (m.A, m.B))
        on_p = sum(p.numel() for p in self.out_norm.parameters()) if self.end_layer != len(self.qwen.layers) else 0
        pr_p = sum(p.numel() for p in self.head.prosody_parameters())
        an_p = sum(p.numel() for p in self.head.answer_parameters())
        rd_p = sum(p.numel() for p in self.head.ready_parameters())
        hd_p = sum(p.numel() for p in self.head.parameters())
        assert pr_p + an_p + rd_p == hd_p, f"Head param partition mismatch: {pr_p}+{an_p}+{rd_p} != {hd_p}"
        tot = ev_p + br_p + rt_p + lr_p + on_p + hd_p
        return dict(
            total_trainable_delta=tot,
            event_gate=ev_p, bridge=br_p, router=rt_p, lora=lr_p, out_norm=on_p,
            head_total=hd_p, prosody=pr_p, answer=an_p, ready=rd_p,
        )


@torch.no_grad()
def prepare_questions(
    model: UnifiedLiveJev,
    tok,
    questions: Sequence[Union[str, Dict]],
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, object]:
    """Encode a mixed batch of yes_no, choice, and score questions for streaming or offline evaluation.

    Each entry in `questions` may be either:
      - a plain string (treated as a `yes_no` question with options `["yes", "no"]`), or
      - a dict with `"question"` and optional `"q_type"` (or `"kind"` / `"answer_type"`:
        `"yes_no"`, `"choice"`, `"score"`) and `"options"` (or `"opts"`).

    Automatically applies `format_question_prefix(q, options=options, q_type=q_type)` so every
    `choice` question receives the Option-Aware Choice prefix cached once before streaming, while
    `yes_no` and `score` questions keep `PREFIX_FMT`.
    """
    dev = torch.device(device) if device is not None else next(model.bridge.parameters()).device
    model._clear_fast_route()
    for li, layer in enumerate(model.qwen.layers[model.start_layer:model.end_layer]):
        layer.self_attn.layer_idx = model.start_layer + li

    q_texts: List[str] = []
    q_types: List[str] = []
    opts_list: List[List[str]] = []
    for item in questions:
        if isinstance(item, str):
            q = item
            q_type = "yes_no"
            opts = ["yes", "no"]
        else:
            q = str(item["question"])
            raw_opts = item.get("options", item.get("opts"))
            raw_type = item.get("q_type", item.get("kind", item.get("answer_type")))
            if raw_type is None and item.get("is_score"):
                raw_type = "score"
            if raw_type is not None:
                q_type = str(raw_type).strip().lower()
            elif raw_opts is not None and len(raw_opts) > 2:
                q_type = "choice"
            elif raw_opts is not None and len(raw_opts) == 2 and [str(o).strip().lower() for o in raw_opts] != ["yes", "no"]:
                q_type = "choice"
            else:
                q_type = "yes_no"

            if q_type == "score":
                opts = [str(o) for o in raw_opts] if raw_opts is not None else [str(i) for i in range(6)]
            elif q_type == "choice":
                if raw_opts is None or len(raw_opts) < 2:
                    raise ValueError(f"Choice question requires at least 2 options: {q!r}")
                opts = [str(o) for o in raw_opts]
            elif q_type == "yes_no":
                opts = [str(o) for o in raw_opts] if raw_opts is not None else ["yes", "no"]
            else:
                raise ValueError(f"Unsupported q_type {q_type!r}; expected 'yes_no', 'choice', or 'score'.")
        q_texts.append(q)
        q_types.append(q_type)
        opts_list.append(opts)

    R = len(q_texts)
    if R == 0:
        raise ValueError("questions must be non-empty")

    texts = sorted(
        set(q_texts)
        | {o for os_ in opts_list for o in os_}
        | {format_hypothesis(q, o) for q, os_ in zip(q_texts, opts_list) for o in os_}
    )
    vecs = model.embed_texts_qwen(texts, tok, dev)
    K_max = max(len(os_) for os_ in opts_list)
    qe = torch.from_numpy(np.stack([vecs[q] for q in q_texts]).astype(np.float32))
    oe = torch.zeros(R, K_max, 2048, dtype=torch.float32)
    om = torch.zeros(R, K_max, dtype=torch.bool)
    for i, (q, os_) in enumerate(zip(q_texts, opts_list)):
        for j, o in enumerate(os_):
            oe[i, j, :1024] = torch.from_numpy(vecs[o])
            oe[i, j, 1024:] = torch.from_numpy(vecs[format_hypothesis(q, o)])
            om[i, j] = True

    is_yn = torch.tensor([qt == "yes_no" for qt in q_types], dtype=torch.bool)
    is_score = torch.tensor([qt == "score" for qt in q_types], dtype=torch.bool)
    Ks = [len(os_) for os_ in opts_list]
    q_prefixes = [
        model.encode_question_text_prefix(tok, q, dev, options=os_, q_type=qt)
        for q, os_, qt in zip(q_texts, opts_list, q_types)
    ]
    return dict(
        q_prefixes=q_prefixes,
        qe=qe,
        oe=oe,
        om=om,
        is_yn=is_yn,
        is_score=is_score,
        Ks=Ks,
        questions=q_texts,
        options=opts_list,
        q_types=q_types,
    )


class _FastEventRunner(nn.Module):
    """Static-shape 1-token Qwen3 L_start..L_end event runner over StaticRingKVCache (CUDA-Graph friendly)."""
    def __init__(self, model: UnifiedLiveJev, ring_cache: StaticRingKVCache):
        super().__init__()
        self.layers = model.qwen.layers[model.start_layer:model.end_layer]
        self.rotary_emb = model.qwen.rotary_emb
        self.out_norm = model.out_norm
        self.ring_cache = ring_cache

    def forward(self, h: torch.Tensor, pos_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        pos_emb = self.rotary_emb(h, pos_ids)
        for li, layer in enumerate(self.layers):
            layer.self_attn.layer_idx = li
            out = layer(h, attention_mask=attn_mask, position_ids=pos_ids, position_embeddings=pos_emb,
                        past_key_values=self.ring_cache, use_cache=True)
            h = out[0] if isinstance(out, tuple) else out
        return self.out_norm(h)[:, 0, :]


class StreamingUnifiedLiveJev:
    """Batched frame-by-frame (80 ms) streaming wrapper for UnifiedLiveJev (B = R single pass).
    Exact numerical parity (<1e-4) with UnifiedLiveJev.forward_call across yes_no, choice, score, and p_ready.
    """
    def __init__(self, model: UnifiedLiveJev, q_prefixes: List[torch.Tensor],
                 qe: torch.Tensor, oe: torch.Tensor, om: torch.Tensor, device: torch.device,
                 is_yn: Optional[torch.Tensor] = None, is_score: Optional[torch.Tensor] = None,
                 Ks: Optional[List[int]] = None, compile_event: bool = False):
        self.model = model
        self.device = torch.device(device)
        self.R = len(q_prefixes)
        self.Lqs = [p.shape[0] for p in q_prefixes]
        self.Lq_max = max(self.Lqs)
        self.qe, self.oe, self.om = qe.to(self.device), oe.to(self.device), om.to(self.device)
        self.is_yn = is_yn.to(self.device) if is_yn is not None else None
        self.is_score = is_score.to(self.device) if is_score is not None else torch.zeros(self.R, dtype=torch.bool, device=self.device)
        self.Ks = Ks if Ks is not None else [int(om[i].sum().item()) for i in range(self.R)]
        self.q_prefixes = [p.to(self.device) for p in q_prefixes]
        self.lm_dtype = model.qwen.embed_tokens.weight.dtype
        self.compile_event = bool(compile_event)
        self._compiled_runner = None
        self._pos_base = torch.tensor([[lq] for lq in self.Lqs], device=self.device, dtype=torch.long)
        with torch.no_grad():
            self.w_route, _ = model.route_questions(self.qe)
        self.reset()

    @classmethod
    def from_questions(
        cls,
        model: UnifiedLiveJev,
        tok,
        questions: Sequence[Union[str, Dict]],
        device: Optional[Union[str, torch.device]] = None,
        compile_event: bool = False,
    ) -> "StreamingUnifiedLiveJev":
        """Build a streaming session from plain-English yes_no, choice, and/or score question specs.

        Automatically applies Option-Aware Choice prefixes to every `choice` question.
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
            compile_event=compile_event,
        )

    @torch.inference_mode()
    def reset(self):
        """Pre-fill batched left-padded prefix KV cache once and initialize StaticRingKVCache + pre-folded LoRA."""
        m = self.model
        n_act = m.end_layer - m.start_layer
        self.n_events = 0
        self.gru_state = None
        self.pros_state: Optional[ProsodyState] = None
        self.cal_sum: Optional[torch.Tensor] = None
        self.cal_cnt = 0

        m._prepare_fast_route(self.w_route, self.lm_dtype)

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
            cmask[i, 0, pad:, pad:] = torch.where(tri, torch.zeros((), device=self.device, dtype=self.lm_dtype),
                                                  torch.full((), float("-inf"), device=self.device, dtype=self.lm_dtype))
            for p_idx in range(pad):
                cmask[i, 0, p_idx, p_idx] = 0.0

        from transformers.cache_utils import DynamicCache
        pos_emb = m.qwen.rotary_emb(h, pos_ids)
        cache = DynamicCache()
        for li, layer in enumerate(m.qwen.layers[m.start_layer:m.end_layer]):
            layer.self_attn.layer_idx = li
            out = layer(h, attention_mask=cmask, position_ids=pos_ids, position_embeddings=pos_emb,
                        past_key_values=cache, use_cache=True)
            h = out[0] if isinstance(out, tuple) else out

        h_norm = m.out_norm(h)
        self.held_h = h_norm[:, -1, :].float().clone()

        tot_len = self.Lq_max + m.w_ev
        k0, _ = _cache_layer_kv(cache, 0)
        H_kv, D_h = k0.shape[1], k0.shape[3]
        k_bufs, v_bufs = [], []
        for li in range(n_act):
            k_li, v_li = _cache_layer_kv(cache, li)
            kb = torch.zeros(self.R, H_kv, tot_len, D_h, device=self.device, dtype=self.lm_dtype)
            vb = torch.zeros(self.R, H_kv, tot_len, D_h, device=self.device, dtype=self.lm_dtype)
            kb[:, :, :self.Lq_max, :].copy_(k_li)
            vb[:, :, :self.Lq_max, :].copy_(v_li)
            k_bufs.append(kb)
            v_bufs.append(vb)
        self.ring_cache = StaticRingKVCache(k_bufs, v_bufs, self.Lq_max, m.w_ev)

        self._static_mask = torch.full((self.R, 1, 1, tot_len), float("-inf"), device=self.device, dtype=self.lm_dtype)
        self._static_mask[:, :, :, :self.Lq_max] = torch.where(
            self.prefix_valid[:, None, None, :],
            torch.zeros((), device=self.device, dtype=self.lm_dtype),
            torch.full((), float("-inf"), device=self.device, dtype=self.lm_dtype),
        )
        self._pos_buf = self._pos_base.clone()

        self._raw_runner = _FastEventRunner(m, self.ring_cache)
        if self.compile_event and self.device.type == "cuda":
            self._event_runner = torch.compile(self._raw_runner, mode="reduce-overhead", fullgraph=False)
        else:
            self._event_runner = self._raw_runner

    def close(self):
        """Restore standard routing mode and layer indices on the underlying model if reused outside streaming."""
        self.model._clear_fast_route()
        for li, layer in enumerate(self.model.qwen.layers[self.model.start_layer:self.model.end_layer]):
            layer.self_attn.layer_idx = self.model.start_layer + li

    @torch.inference_mode()
    def step(self, x_flat_1: torch.Tensor, x_early_1: Optional[torch.Tensor] = None,
             force_event: Optional[bool] = None, return_full: bool = False):
        """Step ONE 80 ms z-scored Moshi frame x_flat_1: [8192] (+ optional x_early_1: [8192] = z-scored [L08, L12])."""
        m = self.model
        x1 = x_flat_1.to(self.device, dtype=torch.float32)
        p_gate_1 = m.gate_probs(x1[None])  # [1, 2]

        emit_vec: Optional[torch.Tensor] = None
        if force_event is not None:
            if force_event:
                emit_vec = x1
        else:
            ag = bool(p_gate_1[0, 0].item() >= 0.5)
            cal = bool(p_gate_1[0, 1].item() >= 0.5)
            if cal:
                self.cal_sum = x1.clone() if self.cal_sum is None else (self.cal_sum + x1)
                self.cal_cnt += 1
            if ag:
                emit_vec = x1
                if self.cal_cnt >= m.caller_stride:
                    self.cal_sum = None
                    self.cal_cnt = 0
            elif cal and self.cal_cnt >= m.caller_stride:
                emit_vec = self.cal_sum / float(self.cal_cnt)
                self.cal_sum = None
                self.cal_cnt = 0
            elif (not cal) and self.cal_cnt > 0:
                emit_vec = self.cal_sum / float(self.cal_cnt)
                self.cal_sum = None
                self.cal_cnt = 0

        fired = emit_vec is not None
        if fired:
            e_l04 = m.bridge(emit_vec[None]).to(self.lm_dtype)             # [1, 1024]
            h = e_l04.unsqueeze(0).expand(self.R, 1, 1024).contiguous()    # [R, 1, 1024]
            slot = self.Lq_max + (self.n_events % m.w_ev)
            self.ring_cache.set_slot(slot)
            if self.n_events < m.w_ev:
                self._static_mask[:, :, :, slot] = 0.0
            self._pos_buf.copy_(self._pos_base + self.n_events)
            h_out = self._event_runner(h, self._pos_buf, self._static_mask)
            self.held_h = h_out.float().clone()
            self.n_events += 1

        # Per-frame Decision & Deferral Head + Dual-Path ProsodyBranch (12.5 Hz)
        h_ev = self.held_h[:, None, :]
        x_live = x1[None, None, :]     # [1, 1, 8192] shared across all R questions
        p_gate = p_gate_1[:, None, :]  # [1, 1, 2]
        xe_live: Optional[torch.Tensor] = None
        if x_early_1 is not None:
            xe = x_early_1.to(self.device, dtype=torch.float32)
            xe_live = xe[None, None, :] if xe.ndim == 1 else (xe[:, None, :] if xe.ndim == 2 else xe)
        ans_lg, rdy_lg, score_cum, self.gru_state, self.pros_state = m.head(
            h_ev, x_live, self.qe, self.oe, self.om,
            gru_state=self.gru_state, is_yn=self.is_yn, return_score=True,
            p_gate=p_gate, pros_state=self.pros_state, return_pros_state=True,
            shared_x=True, x_early=xe_live,
        )
        p_ready = torch.softmax(rdy_lg[:, 0, :], dim=-1)[:, 1].cpu().numpy()
        if return_full:
            probs_list, preds = [], []
            for i in range(self.R):
                k = self.Ks[i]
                if bool(self.is_score[i]):
                    q = torch.sigmoid(score_cum[i, 0, :k - 1])
                    p = coral_level_probs(q).cpu().numpy()
                else:
                    p = torch.softmax(ans_lg[i, 0, :k], dim=-1).cpu().numpy()
                probs_list.append(p)
                preds.append(int(np.argmax(p)))
            return dict(probs=probs_list, pred=np.asarray(preds, dtype=np.int64), p_ready=p_ready, fired=fired)

        p_yes = torch.softmax(ans_lg[:, 0, :2], dim=-1)[:, 0].cpu().numpy()
        return p_yes, p_ready, fired
