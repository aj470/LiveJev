"""Inference helpers: load the released checkpoint and stream yes/no questions over Moshi hidden states.

    model, tok, norm = load_pretrained()
    stream = YesNoStream(model, tok, ["Did the agent apologise?"], norm)
    for frame in states:                      # one [2, 4096] frame per 80 ms (Moshi layers 25 and 32)
        p_yes, p_ready, fired = stream.step(frame)
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from safetensors.torch import load_file

from .model import (
    PREFIX_FMT,
    QWEN_REPO,
    QWEN_REV,
    StreamingUnifiedLiveJev,
    UnifiedLiveJev,
    format_hypothesis,
    format_question_prefix,
    prepare_questions,
)
from .turbo import EdgeTurboStreamingLiveJev, TurboStreamingLiveJev

HF_REPO = "aj4700/LiveJev"
_MODEL_KEYS = (
    "start_layer", "end_layer", "n_experts", "top_k", "lora_rank", "lora_alpha",
    "w_ev", "gate_channels", "caller_stride", "pros_dim", "pros_in_dim", "pros_early_dim",
)


def _hypothesis(question: str, option: str) -> str:
    return format_hypothesis(question, option)


def _fetch(repo_or_dir: str, name: str) -> str:
    if os.path.isdir(repo_or_dir):
        return os.path.join(repo_or_dir, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_or_dir, name)


class Normalizer:
    """Z-scores raw Moshi states [..., 2, 4096] (layers 25, 32) -> [..., 8192],
    and optionally z-scores early acoustic states [..., 2, 4096] (layers 8, 12) -> [..., 8192].
    """

    def __init__(self, path: str):
        n = load_file(path)
        self.mu = torch.stack([n["mu.25"], n["mu.32"]]).float()
        self.sd = torch.stack([n["sd.25"], n["sd.32"]]).float()
        self.has_early = all(k in n for k in ("mu.08", "sd.08", "mu.12", "sd.12"))
        if self.has_early:
            self.mu_early = torch.stack([n["mu.08"], n["mu.12"]]).float()
            self.sd_early = torch.stack([n["sd.08"], n["sd.12"]]).float()
        else:
            self.mu_early = None
            self.sd_early = None

    def __call__(self, states: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(states, dtype=np.float32) if isinstance(states, np.ndarray) else states).float()
        x = (x - self.mu.to(x.device)) / self.sd.to(x.device)
        return x.reshape(*x.shape[:-2], -1)

    def normalize_early(self, early_states: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Z-score optional early Moshi states [..., 2, 4096] (layers 8, 12) -> [..., 8192]."""
        if not self.has_early or self.mu_early is None or self.sd_early is None:
            raise RuntimeError("This normalizer file does not contain early layer (L08/L12) statistics.")
        x = torch.as_tensor(
            np.asarray(early_states, dtype=np.float32) if isinstance(early_states, np.ndarray) else early_states
        ).float()
        x = (x - self.mu_early.to(x.device)) / self.sd_early.to(x.device)
        return x.reshape(*x.shape[:-2], -1)


def load_pretrained(repo_or_dir: str = HF_REPO, device: Union[str, torch.device] = "cpu",
                    base_lm: Optional[str] = None,
                    dtype: Optional[torch.dtype] = None) -> Tuple[UnifiedLiveJev, object, Normalizer]:
    """Load the frozen base LM, attach the LiveJev delta weights, and return (model, tokenizer, normalizer).

    `repo_or_dir` is a Hugging Face repo id or a local folder holding `config.json`,
    `model_delta.safetensors` and `normalizer.safetensors`. `base_lm` may be a local path to
    Qwen3-Embedding-0.6B; by default the pinned revision is downloaded from the Hub.
    """
    from transformers import AutoModel, AutoTokenizer

    device = torch.device(device)
    lm_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
    cfg: Dict = json.load(open(_fetch(repo_or_dir, "config.json")))
    if base_lm is None:
        src, kw = cfg.get("base_lm", QWEN_REPO), {"revision": cfg.get("base_lm_revision", QWEN_REV)}
    else:
        src, kw = base_lm, {}
    tok = AutoTokenizer.from_pretrained(src, **kw)
    qwen = AutoModel.from_pretrained(src, dtype=lm_dtype, **kw).eval()
    model = UnifiedLiveJev(qwen, drop=0.0, **{k: cfg[k] for k in _MODEL_KEYS if k in cfg}).to(device)
    for layer in model.qwen.layers:
        layer.to(lm_dtype)
    for m in model.lora_modules:
        m.A.data = m.A.data.float()
        m.B.data = m.B.data.float()
    model.qwen.embed_tokens.to(lm_dtype)
    model.qwen.norm.to(lm_dtype)
    model.event_gate.float()
    model.bridge.float()
    model.router.float()
    model.head.float()
    model.load_delta_state(load_file(_fetch(repo_or_dir, "model_delta.safetensors")), strict=True)
    model.eval()
    return model, tok, Normalizer(_fetch(repo_or_dir, "normalizer.safetensors"))


class YesNoStream:
    """Streams any number of yes/no questions (about the caller or the agent) over one call.

    Call `step` once per 80 ms frame with the raw Moshi states for that frame, shape [2, 4096]
    (layer 25 then layer 32), plus an optional early acoustic frame [2, 4096] (layers 8 and 12).
    It returns, per question, P(yes) and P(READY). Read the answer when P(READY) >= 0.5; below
    that the model is deferring.

    Acceleration options:
      - `turbo=True` (GPU CUDA): enables `TurboStreamingLiveJev` (fused QKV/GateUp + fused Q/V LoRA
        + Dual Static CUDA Graphs + optional `quantize="int8wo"` -> 7.04 ms bf16 / 6.04 ms int8wo
        active events and 0.47 ms idle frames on an NVIDIA L4).
      - `backend="mlx_fp16" | "mps_fused_fp16" | "cpu_fused_fp16" | ...` (Apple Silicon / CPU):
        enables `EdgeTurboStreamingLiveJev` (`FastHeadRunner` + fused event runner).
    """

    def __init__(self, model: UnifiedLiveJev, tok, questions: Sequence[str], normalizer: Normalizer,
                 device: Optional[Union[str, torch.device]] = None, compile_event: bool = False,
                 turbo: bool = False, quantize: str = "none", backend: Optional[str] = None):
        self.questions: List[str] = list(questions)
        self.norm = normalizer
        dev = torch.device(device) if device is not None else next(model.bridge.parameters()).device
        R = len(self.questions)
        texts = sorted(set(self.questions) | {"yes", "no"}
                       | {_hypothesis(q, o) for q in self.questions for o in ("yes", "no")})
        vecs = model.embed_texts_qwen(texts, tok, dev)
        qe = torch.from_numpy(np.stack([vecs[q] for q in self.questions]).astype(np.float32))
        oe = torch.zeros(R, 2, 2048, dtype=torch.float32)
        for i, q in enumerate(self.questions):
            for j, o in enumerate(("yes", "no")):
                oe[i, j, :1024] = torch.from_numpy(vecs[o])
                oe[i, j, 1024:] = torch.from_numpy(vecs[_hypothesis(q, o)])
        prefixes = []
        with torch.no_grad():
            for q in self.questions:
                prefix_text = format_question_prefix(q, options=("yes", "no"), q_type="yes_no")
                ids = tok(prefix_text, add_special_tokens=False).input_ids
                prefixes.append(model.encode_question_prefix(ids, dev))
        om = torch.ones(R, 2, dtype=torch.bool)
        is_yn = torch.ones(R, dtype=torch.bool)
        if backend is not None:
            self._stream = EdgeTurboStreamingLiveJev(
                model, prefixes, qe, oe, om, backend=backend, is_yn=is_yn,
            )
        elif turbo:
            self._stream = TurboStreamingLiveJev(
                model, prefixes, qe, oe, om, dev, is_yn=is_yn,
                quantize=quantize, use_cuda_graph=(dev.type == "cuda"),
            )
        else:
            self._stream = StreamingUnifiedLiveJev(
                model, prefixes, qe, oe, om, dev, is_yn=is_yn, compile_event=compile_event,
            )

    def reset(self) -> None:
        self._stream.reset()

    def close(self) -> None:
        self._stream.close()

    def step(self, frame: Union[np.ndarray, torch.Tensor],
             early_frame: Optional[Union[np.ndarray, torch.Tensor]] = None) -> Tuple[np.ndarray, np.ndarray, bool]:
        """One raw frame [2, 4096] -> (p_yes [R], p_ready [R], whether the language model ran on this frame)."""
        x_early = self.norm.normalize_early(early_frame) if early_frame is not None else None
        p_yes, p_ready, fired = self._stream.step(self.norm(frame), x_early_1=x_early)
        return np.asarray(p_yes, dtype=np.float32), np.asarray(p_ready, dtype=np.float32), bool(fired)


class DecisionStream:
    """Streams any mix of yes_no, choice, and score questions over one call.

    Each item in `questions` can be a plain string (`yes_no`) or a dict with `"question"`,
    optional `"q_type"` (`"yes_no"`, `"choice"`, `"score"`), and optional `"options"`.
    Choice questions automatically receive the Option-Aware Choice prefix cached once before
    streaming; yes_no and score questions keep `PREFIX_FMT`.
    """

    def __init__(self, model: UnifiedLiveJev, tok, questions: Sequence[Union[str, Dict]], normalizer: Normalizer,
                 device: Optional[Union[str, torch.device]] = None, compile_event: bool = False,
                 turbo: bool = False, quantize: str = "none", backend: Optional[str] = None):
        self.norm = normalizer
        dev = torch.device(device) if device is not None else next(model.bridge.parameters()).device
        prep = prepare_questions(model, tok, questions, device=dev)
        self.questions: List[str] = prep["questions"]
        self.options: List[List[str]] = prep["options"]
        self.q_types: List[str] = prep["q_types"]
        if backend is not None:
            self._stream = EdgeTurboStreamingLiveJev(
                model, prep["q_prefixes"], prep["qe"], prep["oe"], prep["om"],
                backend=backend, is_yn=prep["is_yn"], is_score=prep["is_score"], Ks=prep["Ks"],
            )
        elif turbo:
            self._stream = TurboStreamingLiveJev(
                model, prep["q_prefixes"], prep["qe"], prep["oe"], prep["om"], dev,
                is_yn=prep["is_yn"], is_score=prep["is_score"], Ks=prep["Ks"],
                quantize=quantize, use_cuda_graph=(dev.type == "cuda"),
            )
        else:
            self._stream = StreamingUnifiedLiveJev(
                model, prep["q_prefixes"], prep["qe"], prep["oe"], prep["om"], dev,
                is_yn=prep["is_yn"], is_score=prep["is_score"], Ks=prep["Ks"],
                compile_event=compile_event,
            )

    def reset(self) -> None:
        self._stream.reset()

    def close(self) -> None:
        self._stream.close()

    def step(self, frame: Union[np.ndarray, torch.Tensor],
             early_frame: Optional[Union[np.ndarray, torch.Tensor]] = None) -> Dict[str, object]:
        """One raw frame [2, 4096] -> dict(probs, pred, p_ready, fired)."""
        x_early = self.norm.normalize_early(early_frame) if early_frame is not None else None
        return self._stream.step(self.norm(frame), x_early_1=x_early, return_full=True)
