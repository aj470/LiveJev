"""Run LiveJev on a sample call: 5 caller questions + 5 agent questions, streamed frame by frame.

    python examples/quickstart.py

Downloads the LiveJev weights and a sample call (hidden states captured from Moshi during a scripted
call with a fictional bank) from the Hugging Face model repo, then prints each answer the moment the
model says READY.
"""
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livejev import HF_REPO, YesNoStream, load_pretrained  # noqa: E402

torch.set_num_threads(2)
model, tok, norm = load_pretrained(HF_REPO)

call = json.load(open(hf_hub_download(HF_REPO, "examples/harbor_bank_call.json")))
states = load_file(hf_hub_download(HF_REPO, "examples/harbor_bank_call.safetensors"))["states"]  # [T, 2, 4096]
cards = call["questions"]
stream = YesNoStream(model, tok, [c["question"] for c in cards], norm, backend="cpu_fused_fp32")
# On CUDA GPUs, pass device="cuda" to load_pretrained and turbo=True (optionally quantize="int8wo").
# On Apple Silicon, try backend="mlx_fp16" or backend="mps_fused_fp16" for 10.8–21.7 ms active events.

was_ready = [False] * len(cards)
for t in range(states.shape[0]):
    p_yes, p_ready, _ = stream.step(states[t])
    for i, c in enumerate(cards):
        ready = bool(p_ready[i] >= 0.5)
        if ready and not was_ready[i]:
            answer = "YES" if p_yes[i] >= 0.5 else "no"
            print(f"{t * 0.08:6.1f}s  {c['side']:6s}  {answer:3s}  ({p_yes[i]:.2f})  {c['question']}")
        was_ready[i] = ready
