# LiveJev: Architecture

> **Summary**: Single symmetrical model (`24.71M` trained parameters) monitoring **both Caller and Agent**, covering spoken intent, commitments, and vocal prosody, directly from **Moshi 7B's internal hidden states** (`block 25` + final normalized output `"32"`, plus an optional early acoustic tap at `blocks 8 + 12`, at 12.5 Hz / 80 ms frames), with **speech-to-text embedding alignment**, an **option-aware choice prefix**, **zero ASR**, **zero spoken text tokens**, **zero external audio encoder**, and **zero hand rules** at inference (single fixed `0.5` cut).

---

## 1. End-to-End Architecture Diagram

![LiveJev architecture: Moshi layer states pass through a normalizer and an activity gate; only event frames run through Qwen3-Embedding-0.6B with fused QKV/GateUp and routed LoRA experts; an answer head with a 3-pathway causal prosody branch and a READY/DEFER head respond on every frame.](docs/livejev_architecture.png)

*LiveJev reads Moshi 7B hidden states every 80 ms (`block 25` + `"32"`, plus optional early `L08+L12` for prosody; `L25`-only drop-in retains `84.2%` CREMA-D / `82.2%` RAVDESS 6-emotion AUC within `0.1–0.2` pts on our 168-clip real-human test). A small gate picks the event frames (~16–20%), and only those pass through a speech-to-text aligned linear bridge into frozen `Qwen3-Embedding-0.6B` (`layers 4–27`, 0-indexed) with fused QKV/GateUp, pre-folded routed LoRA, an option-aware cached prefix for multi-way `choice`, and a static ring-buffer KV cache under static CUDA graphs. A shared-audio causal `ProsodyBranch` (`4.53M`) reads `L25` (+ optional `L08+L12`) through a causal `GRU(256)` and `caller_active`-gated running `[mean, max]` accumulator into three zero-initialized gated pathways (`Δh_pros`, `Δyn`, `Δscore`), while a trained FiLM-conditioned GRU (held fixed during final alignment and fine-tuning) emits per-frame `READY / DEFER` at a fixed `0.5` cut.* ([SVG](docs/livejev_architecture.svg) · [PDF](docs/livejev_architecture.pdf))

---

## 2. Streaming Execution Flow (Per 80 ms Frame)

```mermaid
sequenceDiagram
    participant Moshi as "Moshi 7B (frozen, 12.5 Hz)"
    participant Gate as "StateActivityGate + ProsodyBranch (4.53M)"
    participant Qwen as "Turbo Qwen3 L04-L27 (Fused QKV/GateUp + Folded Q/V LoRA + Ring KV)"
    participant Head as "Answer (3 Gated Prosody Paths) + READY/DEFER Heads"

    Note over Moshi,Head: Before call starts (once): format option-aware Choice prefix, fuse QKV/GateUp, pre-fold top-2 Q/V/O LoRA, prefill StaticRingKVCache (+ capture Static CUDA Graphs on NVIDIA GPU)
    loop Every 80 ms Frame t
        Moshi->>Gate: x_t = z_score(concat(L25_t, L32_t)) [8192] (+ opt. L08+L12)
        Gate->>Gate: p_word, p_call = sigmoid(Linear(x_t)) & shared ProsodyGRU(256) + caller-gated [mean, max]
        alt Non-event frame (~80-84% of frames)
            Note over Qwen: 0.0 ms LM compute (hold previous h_ev)
            Gate->>Head: x_t + held h_ev + pros_t + p_t
            Head-->>Head: Per-Frame Head (~0.47 ms L4 CUDA Graph bf16 / 0.73 ms M4 Pro MLX FP16)
        else Event frame (~16-20%: Moshi word OR 4-frame caller mean OR silence flush)
            Gate->>Qwen: emit_vec -> Aligned PlatonicBridge -> L04 input [R, 1, 1024]
            Qwen->>Qwen: Event Step B=R over StaticRingKVCache (~7.04 ms L4 CUDA Graph bf16 / 6.04 ms int8wo / 10.80 ms M4 Pro MLX FP16)
            Qwen->>Head: Updated h_ev [R, 1024]
            Head-->>Head: Answer (Δh_pros, Δyn, Δscore) + READY GRU
        end
    end
```

---

## 3. Component-by-Component Breakdown

Exact trained parameter counts from the released `model_delta.safetensors` checkpoint (**`24,705,570`** trained parameters total, zero extra parameters added for speech-to-text alignment or option-aware choice, excluding the frozen `8,389,633`-value post-alignment bridge anchor `W0, b0, anchored` stored for training regularization; `Qwen/Qwen3-Embedding-0.6B` and `kyutai/moshiko-pytorch-bf16` remain frozen):

| Component | Spec | Trained Parameters | Role |
|---|---|---:|---|
| **Shared Normalizer** | `mu, sd` for Moshi block `25`, final norm `"32"`, and optional `L08+L12` | Frozen buffers | Shared identically across caller and agent sides. |
| **2-Channel `StateActivityGate`** | `Linear(8192 -> 2)`, unweighted BCE, fixed `0.5` cut (fitted first, then fixed) | **16,386** | Pure state-only event detector: agent word completion (**95.1% F1**) and caller speech (**98.4% F1**). Triggers LM on `16.05%` of agent VAL frames and `20.0%` of caller VAL frames. |
| **Causal Event Builder** | Agent word frame, OR mean of every `4` active caller frames (`320 ms`) + flush partial buffer on first silent frame | 0 | Causal streaming event compression with zero lag at caller turn end. |
| **`PlatonicBridge` (`L04`)** | `Linear(8192 -> 1024)` ridge-initialized into Qwen3 layer 4, then aligned via contrastive speech-to-text InfoNCE + cosine/MSE distillation (`anchor_weight = 0.005` during alignment; re-anchored at `0.05` on the agent stream during joint fine-tuning) | **8,389,632** | Projects Moshi hidden-state events directly into frozen Qwen3 layer 4 semantic space (`99.4%` LibriSpeech `dev-clean` R@1, `95.0%` AMI-IHM val R@1; `100.0%` R@1/R@5 retained post-fine-tuning on `n=250`), skipping layers `0–3`. |
| **Option-Aware Choice Prefix** | `format_choice_prefix` / `format_question_prefix` (`DecisionStream` / `prepare_questions`): appends `Options:\n1. ...\nK. ...` to the cached prefix for `choice` (`K > 2`); `yes_no` and `score` keep `"Question: {q}\nWhat was said:"` | 0 | Prefilled once into `StaticRingKVCache` before the call starts so Qwen3 layers `4–27` attend over every candidate option as audio events arrive (`+11.6` pts on MINDS-14 14-way Choice, `+9.5` pts on SLURP 18-way Choice). |
| **Frozen `Qwen3-Embedding-0.6B` + `TaskMoE-LoRA`** | Frozen layers `4–27` (0-indexed, 24 of 28 layers) + `E=4, top-k=2, r=8, alpha=16` LoRA on `q_proj, v_proj, o_proj` | **6,291,456** | Batched semantic event reader (`B = R` questions) with `StaticRingKVCache` retaining the full question prefix plus the last `w_ev = 24` event tokens. |
| **Question Expert Router** | `Linear(1024 -> 4)` on static unit-norm question embedding `e_q` | **4,100** | Selects top-2 LoRA experts once per question before the call starts; folded into contiguous `bmm` matrices at `reset()`. |
| **Causal `ProsodyBranch`** | `L25` (`4096 -> 256` + LN, dropping `L32`) + optional early `L08+L12` (`8192 -> 256` + LN, 25% modality dropout) → shared causal `GRU(256)` + `caller_active`-gated running `[mean, max]` accumulator → `768 -> 256` fusion → FiLM(`e_q`) → 3 zero-init gated pathways (`Δh_pros`, `Δyn`, `Δscore`) | **4,531,207** | Reads vocal prosody directly once per frame across all `R` questions and holds utterance prosody across trailing silence. On the 168-clip real-human test, `L25`-only drop-in stays within `0.1–0.2` pts on 6-emotion AUC (`84.2%` CREMA-D / `82.2%` RAVDESS vs. `84.3% / 82.4%`) and adds `+0.8–2.2` pts BA when `L08+L12` is supplied. |
| **Decoupled Answer Head** | Scaled cosine on prosody-fused `h_eff` vs `e_k [2048]` (`yes_no` adds a 2-class linear term + gated `Δyn`); CORAL ordinal regression (`<= 16` levels) + gated `Δscore` | **1,451,539** | Symmetrical answer prediction for `yes_no`, `choice`, and ordinal `score`. |
| **Temporal `READY / DEFER` Head** | 1-layer causal GRU (`256-dim`) fusing layer-normalized projections of unmodified `h_ev`, `x_t`, and `p_t`, FiLM-modulated by `e_q` (`cut = 0.5`, frozen during alignment & joint decision fine-tuning) | **4,021,250** | Per-frame `READY / DEFER` timing without hand rules; separates caller (`Moshi speaking -> DEFER`) and agent (`Moshi speaking -> READY`) behavior via `e_q` conditioning. |
| **Total Trained Parameters** | `model_delta.safetensors` (excluding frozen anchor copy) | **24,705,570** (`24.71M`) | `Qwen3-Embedding-0.6B` (pinned rev `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`) and Moshi 7B remain frozen. |

---

## 4. Turbo Streaming Optimizations & Speed Profile

LiveJev's `TurboStreamingLiveJev` engine eliminates kernel-launch overhead with **exact numerical parity** (verified in IEEE FP32 with TF32 disabled on RTX A5000 against parallel `forward_call` over `42` ring-buffer wraparound events `> w_ev = 24` with the option-aware choice prefix enabled: `max_abs_diff = 2.68e-06` (`<= 2.69e-06`) with early taps and `2.50e-06` (`<= 2.51e-06`) without):

1. **Fused QKV & Gate/Up Projections (`168 → 96` Qwen linears)**: Concatenates `(q, k, v)` and `(gate, up)` weights across all 24 active Qwen3 layers at setup.
2. **Fused Q/V Pre-Folded LoRA (`144 → 120` BMM launches)**: Pre-folds the `top_k = 2` active LoRA experts per question at `reset()` and shares the `x · A` projection across `q_proj` and `v_proj`.
3. **Zero-Copy GQA SDPA over `StaticRingKVCache`**: Pre-allocates `[R, H_kv, Lq_max + w_ev, D_h]` buffers once at `reset()` and updates circularly in-place with zero KV copies.
4. **Static CUDA Graphs (Event, Gate, and Head)**: Captures separate static CUDA graphs for the 24-layer Qwen3 event step, the per-frame gate, and the prosody/decision heads, cutting L4 idle latency by **`4.7×`** (`2.22 ms → 0.47 ms`).

### Standalone NVIDIA L4 GPU (`24 GB`, `18%` Event Rate, Excluding Moshi)

Both the NVIDIA L4 GPU (static CUDA graphs in `bf16` / `int8wo`) and Apple M4 Pro (MLX `fp16`) standalone streaming speed benchmarks below (`7.04 ms` / `6.04 ms` / `10.80 ms`, excluding Moshi) were measured on the **pre-alignment (earlier) checkpoint** with identical `24.71M`-parameter architecture and tensor shapes (`eval/RESULT_L4_STANDALONE_SPEED.json`):

| Configuration | `Q` | Event Med (p95) | Idle Med | Amortized (Host / GPU-res) | Est. Concurrent Calls (1× L4) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`StaticRingKVCache` + Event Graph, `bf16`) | 10 | `8.38` (`8.72`) ms | `2.22 ms` | `3.33 ms` / - | `~24` | `1,524 MB` |
| **`Turbo bf16` (Dual Graphs, zero extra deps)** | **10** | **`7.04` (`7.15`) ms** | **`0.47 ms`** | **`1.65` / `1.55 ms`** | **`~48–52`** | `2,167 MB` |
| **`Turbo int8wo` (`torchao` opt-in)** | **10** | **`6.04` (`6.12`) ms** | **`0.49 ms`** | **`1.49` / `1.38 ms`** | **`~54–58`** | `2,120 MB` |
| `Turbo bf16` / `Turbo int8wo` | 20 | `7.73` / `6.88 ms` | `0.47` / `0.50 ms` | `1.78` / `1.65 ms` | `~45–47` / `~49–52` | `2,284` / `2,198 MB` |
| `Turbo bf16` / `Turbo int8wo` | 40 | `9.08` / `8.34 ms` | `0.52` / `0.55 ms` | `2.06` / `1.95 ms` | `~39–42` / `~41–44` | `2,567` / `2,339 MB` (`-227 MB`) |

**Quantization ablation notes (L4 latency; 168-clip accuracy on Apple Silicon MPS `bf16` on the pre-alignment checkpoint with identical frozen Qwen3 backbone):**
- **`int8wo`** (per-channel symmetric int8 weight-only on the 96 frozen fused Qwen3 linears; all trained delta layers stay in high precision): stayed within `0.4–0.7` pts on BA (`+0.2–0.3` pts 6-emotion AUC, `0.0%` control FP).
- **`int4wo`** (`2.74 ms` active at `Q=10`): **rejected**: degraded lexical content by `-8.6` pts and CREMA-D BA by `-1.9` pts.
- **`fp8`** weight-only (`27.18 ms` active at `Q=10`): **rejected**: `3.9×` slower than `bf16` on L4.

### Apple M4 Pro Laptop (`Q = 10` Simultaneous Questions, Offline Replay)

Verified against FP32 reference across both the 100-frame (`13%` event) benchmark and the full `57.9 s` (`724`-frame, `20%` event) Harbor Bank call (`7,240` question-frame cells):

| Backend | 100-Frame Active / Idle / Amortized | 57.9 s Harbor Bank Total (Active / Idle) | Harbor Bank Combined Flips (`7,240` cells) |
|---|---:|---:|---:|
| **`mlx_fp16` (Apple Silicon MLX)** | **`10.80` / `0.73` / `2.16 ms`** | **`2.10 s` (`27.6×` RT replay, excl. Moshi; `11.10` / `0.67 ms`)** | **`0.0%` (`0` flips)** |
| `mps_fused_fp16` (PyTorch-only MPS) | `21.70` / `0.81` / `4.12 ms` | `3.99 s` (`14.5×` RT; `21.25` / `0.80 ms`) | `0.0%` (`0` flips) |
| `cpu_fused_fp16` (`4t` / `8t`, zero GPU contention) | `44.58` / `35.53 ms` active · `0.68` / `0.80 ms` idle | - | `0.0%` (100-frame) |
| `cpu_fused_fp32_2t` (exact `0.0` diff reference) | `61.99` / `0.67` / `8.68 ms` | `9.57 s` (`6.1×` RT; `63.15` / `0.67 ms`) | `0.0%` (`0.0` max diff) |

*Note*: Standalone NVIDIA L4 GPU (static CUDA graphs in `bf16` / `int8wo`) and Apple M4 Pro (MLX `fp16`) timings measure LiveJev in isolation (excluding Moshi 7B) on the pre-alignment (earlier) checkpoint with identical architecture and tensor shapes. Co-resident end-to-end latency beside a live Moshi 7B on one GPU or Apple Silicon remains to be benchmarked.

---

## 5. Symmetrical Primitives vs. Dataset Label Coverage

The architecture and heads are 100% symmetrical across caller and agent questions and support `yes_no`, `choice`, and CORAL `score` on both sides. The evaluation asymmetry reflects dataset label coverage only:

| Primitive | Caller & Real-Human Corpora | Agent Corpus |
|---|---|---|
| **`yes_no`** (`K = 2`) | Customer-support (`33,572`), Multi-accent caller subset, CREMA-D (`64` actors), EMNS, LibriSpeech, Open-Domain QA (`46,864` train / `2,379` val) | `1,780` train / `106` val / `173` re-test calls (`1,464` planned val; `1,886` planned re-test) |
| **`choice`** (`K > 2`) | Customer-support (`9,293`), Multi-accent caller subset, 6-way emotion (CREMA-D/EMNS), 4-way content (LibriSpeech), Open-Domain QA (`20,913` train / `700` val, `K = 3..18`) | `0` labeled rows (unmeasured on agent side) |
| **`score`** (`0–5` / `0–10` CORAL) | Customer-support (`7,009`), Multi-accent caller subset, intensity-mapped `0–5` upset (CREMA-D/EMNS/LibriSpeech) | `0` labeled rows (unmeasured on agent side) |
