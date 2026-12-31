# LiveJev

> **Experimental Research Release**
> **LiveJev** is a single, symmetrical, **state-only** streaming decision model that monitors **both Caller and Agent sides**, covering spoken intent, commitments, and vocal tone, directly from **Moshi 7B** internal hidden states (`block 25` + final normalized output `"32"`, plus an optional early acoustic tap at `blocks 8 + 12`, at `12.5 Hz` / `80 ms` frames), with **speech-to-text embedding alignment**, an **option-aware choice prefix**, **zero ASR**, **zero spoken text tokens**, and **zero hand rules** at inference (single fixed `0.5` cut).
>
> *LiveJev is an independent research project inspired by typed decision interfaces and is not affiliated with or endorsed by TypeSafe AI.*

![LiveJev demo reel: the model flags an agent's refund promise mid-sentence in a scripted demo call](docs/assets/LiveJev_demo.gif)

*[▶ Watch the 58-second reel (1080p, with sound)](docs/assets/LiveJev_Launch_Reel.mp4) · [Same Words, Different Tone (16 s)](docs/assets/LiveJev_Emotion_Demo.mp4) · [Thumbnail](docs/assets/LiveJev_thumbnail.jpg) · [Paper PDF](paper/LiveJev.pdf)*

*The call clips in the reel are recordings of LiveJev's outputs on scripted demo calls with fictional brands. The on-screen rule and follow-up actions are app behavior drawn around those outputs. Summary figures in the reel refer to scripted calls: `90.6%` agent turn-end BA on the 173-call re-test, `90.0%` caller validation endpoint accuracy, and `74.9%` caller first-READY accuracy. The tone clips are real recordings of an unseen CREMA-D test speaker (ODbL 1.0); demo video audio (ElevenLabs narration/SFX and CREMA-D clips) is separate from the Apache-2.0 code and weights license. With ten concurrent questions on the pre-alignment checkpoint (identical architecture and tensor shapes, excluding Moshi), median active-event latency was **7.04 ms** (`bf16`) / **6.04 ms** (`int8wo`) with **0.47 ms** idle on an NVIDIA L4 GPU using static CUDA graphs (`1.65 / 1.49 ms` amortized), and **10.80 ms** active (`0.73 ms` idle, `2.16 ms` amortized) on an Apple M4 Pro laptop using MLX in `fp16`; see [ARCHITECTURE.md](ARCHITECTURE.md).*

---

## 1. Key Highlights

- **One Symmetrical Model for Both Speakers (`24.71M` Trained Params)**: Monitors caller intent, vocal tone, and agent commitments/compliance simultaneously in one batched frozen `Qwen3-Embedding-0.6B` (`layers 4–27`, 0-indexed) + `TaskMoE-LoRA` + causal `ProsodyBranch` (`4.53M` params) forward pass.
- **Speech-to-Text Bridge Alignment + Option-Aware Choice Prefix**: Contrastive speech-to-text embedding alignment over `11,823` `CC-BY-4.0` LibriSpeech + AMI-IHM utterances boosts held-out retrieval to **`99.4%` R@1** (`100.0%` R@5) on LibriSpeech `dev-clean` (`n=500`; `100.0%` retained post-fine-tuning) and **`95.0%` R@1** (`98.0%` R@5) on AMI-IHM (`n=200`). Conditioning the static cached prefix on candidate options (`format_choice_prefix` / `DecisionStream`) lifts 14-way MINDS-14 Choice by **`+11.6` pts** (`66.3% -> 77.9%`) and 18-way SLURP Choice by **`+9.5` pts** (`24.8% -> 34.3%`) with zero added parameters.
- **Strong Agent & Caller Tracking, Zero Hand Rules**: Reaches **`90.6%` BA** (`85.7%` TPR, `4.4%` FA, `1 / 135,070` caller-speech question-frame READY leaks across `13,618` distinct active frames) on the `173`-call unseen-topic agent re-test and **`90.0%`** endpoint accuracy (`96.9%` `yes_no`, `88.9%` `choice`, `89.3%` `score ±1`) on `5,382` caller VAL rows at a single fixed `0.5` cut (`hand_rules: false`).
- **Matches or Exceeds `4.2B–4.7B` Offline Audio-Jev Baselines on Real-Human Vocal Emotion & Closes Short-Clip Lexical Words**: On `168` held-out real-human clips (`72` CREMA-D clips from `12` unseen test actors on sentence `DFA` plus `96` held-out RAVDESS clips from `16` actors), achieves **`84.3%` / `78.3%` BA** on unseen CREMA-D actors/sentence and **`82.4%` / `73.7%` BA** (`83.2%` / `73.6%` at `READY`) on strictly evaluation-only RAVDESS with **`0.0% / 0.0%`** support control FPs and **`99.5%` / `100.0%`** `"jacket"` / `"door"` lexical AUC.
- **Non-Emotion Spoken Intent Evaluation (`600` Clips, Held-Out Real Audio)**: On `294` MINDS-14 banking intents + `306` SLURP test smart-assistant commands (original real-human recordings never trained on, though the multi-accent caller TTS pool included `27` MINDS-14-derived and MASSIVE-derived synthetic texts; excluding exact transcript matches gives `77.6%` and `34.2%` Choice), LiveJev beats `0.93B` `Qwen-Audio-3.1-Jev-Tiny` across every metric on both corpora and sits within `3.8` pts on MINDS-14 `Noul` of `Laya` and `4.39B` `Vega-U 4B`, while trailing `4B` models and ASR+text cascades on 14/18-way Choice and noisy SLURP commands.
- **Turbo GPU & Apple Silicon Streaming (`TurboStreamingLiveJev` / `EdgeTurboStreamingLiveJev`)**: With ten concurrent questions on the pre-alignment checkpoint (identical architecture and tensor shapes, excluding Moshi), median active-event latency was **`7.04 ms` active / `0.47 ms` idle** (`1.65 ms` amortized, `bf16`) and **`6.04 ms` active / `0.49 ms` idle** (`1.49 ms` amortized, opt-in `int8wo`) on an NVIDIA L4 GPU using static CUDA graphs, and **`10.80 ms` active / `0.73 ms` idle** on Apple M4 Pro using MLX in `fp16` (`2.10 s` for saved-state replay of a `57.9 s` call, `27.6×` real time excluding Moshi extraction).

---

## 2. Architecture Overview

![LiveJev architecture: Moshi layer states pass through a normalizer and an activity gate; only event frames run through Qwen3-Embedding-0.6B with fused QKV/GateUp and routed LoRA experts; an answer head with a 3-pathway causal prosody branch and a READY/DEFER head respond on every frame.](docs/livejev_architecture.png)

*LiveJev reads Moshi 7B hidden states (`block 25` + final normalized `"32"`, plus optional early `L08+L12` for prosody; `L25`-only drop-in stays within `0.1–0.2` pts on 6-emotion AUC) every `80 ms`; a small gate picks the event frames (~16–20%), and only those pass through a speech-to-text aligned linear bridge into frozen `Qwen3-Embedding-0.6B` (`layers 4–27`, 0-indexed) with fused QKV/GateUp, pre-folded routed LoRA, an option-aware cached prefix for multi-way `choice`, and a static ring-buffer KV cache under static CUDA graphs. A shared-audio causal `ProsodyBranch` (`4.53M`) reads `L25` (+ optional `L08+L12`) through a causal `GRU(256)` and `caller_active`-gated `[mean, max]` accumulator into three zero-initialized gated pathways (`Δh_pros`, `Δyn`, `Δscore`), while a trained FiLM-conditioned GRU (held fixed during final alignment and fine-tuning) emits per-frame `READY / DEFER` at a fixed `0.5` cut with zero ASR or hand rules.* ([SVG](docs/livejev_architecture.svg) · [PDF](docs/livejev_architecture.pdf))

See [ARCHITECTURE.md](ARCHITECTURE.md) for the exact parameter breakdown, streaming optimizations, and L4 / Apple M4 Pro latency benchmarks, and [paper/LiveJev.pdf](paper/LiveJev.pdf) for the full 9-page technical report.

---

## 3. Verified Metrics (Raw `0.5` Cut, Zero Hand Rules)

### Agent Side: Validation (106 calls, 1,464 planned rows) & Held-Out Re-Test (173 Unseen-Topic Calls, 48 Cross-Talk)

Evaluated at raw `0.5` cut with **zero hand rules** on `173` unseen-topic agent calls (`1,886` planned rows: `307` yes / `1,579` no; `5,129` all pairs) never used for training or checkpoint selection. 95% confidence intervals via 5,000-sample whole-call bootstrap ([eval/RESULT_AGENT_RETEST.json](eval/RESULT_AGENT_RETEST.json)).

| Metric (Planned Rows, Raw `0.5` Cut) | VAL (106 calls) | Re-Test (173 calls) | 95% Call Bootstrap CI (Re-Test) |
|---|---:|---:|---|
| **Balanced Accuracy @ Turn End (`BA_end`)** | **91.6%** | **90.6%** | `87.9–93.0%` |
| **Balanced Accuracy @ First READY (`BA_commit`)** | **91.0%** | **90.4%** | `87.7–92.7%` |
| **True Positive Rate (`TPR_end` / `TPR_commit`)** | **86.8%** / **86.5%** | **85.7%** / **86.3%** | `80.3–90.4%` / `81.3–90.8%` |
| **False Alarm Rate (`FA_end` / `FA_commit`)** | **3.5%** / **4.5%** | **4.4%** / **5.6%** | `3.1–6.0%` / `4.0–7.3%` |
| **Precision (`prec_end` / `prec_commit`)** | **89.8%** (`335/373`) / **87.4%** (`334/382`) | **79.0%** (`263/333`) / **75.1%** (`265/353`) | `72.1–84.9%` / `67.8–81.4%` |
| Hard Negatives (`near_miss + polarity`, `647` rows) | 9.0% | **8.4%** | `5.3–11.8%` |
| Cross-Talk False Alarms (`324` `no` rows) | - | **8.0%** | `4.1–12.4%` |
| Too-Early READY (`> 3` frames before settle word) | 6.6% | **6.4%** | `3.8–9.4%` |
| Median first READY after settle word | **4 frames** (`0.32 s`) | **5 frames** (`0.40 s`) | - |
| READY before turn ends (correct `yes` rows) | 95.2% | **95.9%** | - |
| READY Flicker (rows) | 8.9% (`131 / 1,464`) | **7.5%** (`141 / 1,886`) | - |
| **Caller-speech question-frames marked READY (agent cards; `13,618` distinct active frames)** | **0** | **1 of 135,070** (`0.0007%`) | - |

> *Disclosure:* This 173-call set is a held-out re-test (strictly topic-, script-, wording-, and voice-disjoint from training), not a fresh blind test: earlier checkpoints were scored on the same calls and informed later design choices. It contains `307` `yes` rows and uses dictated Moshi replies with synthetic caller audio and offline teacher labels. Agent train/val (`1,780 / 106` calls) are clip-disjoint but share `493` of `566` validation question strings and `4` synthetic voices.

### Caller Side: Validation Only (283 clips, 5,382 rows)

There is no held-out caller test set on the customer-support multi-turn corpus (train/val `3,190 / 283` clips have zero shared clip IDs, but all `29` validation question templates appear in training and synthetic TTS voices are reused). Under raw `0.5` cut with zero hand rules at inference, LiveJev achieves `90.0%` endpoint accuracy:

| Metric | LiveJev Raw (`0.5`, 0 rules) | LiveJev Matched Rules (`run=3`) | Caller-Only Baseline (`run=3`) |
|---|---:|---:|---:|
| **Accuracy @ Endpoint (`acc_at_endpoint`)** | **90.0%** | **90.0%** | 90.8% |
| **Accuracy @ First READY (`acc_at_ready`)** | **74.9%** | **74.1%** | 75.6% |
| **Commit Rate** | 86.4% | 83.4% | 86.4% |
| **Premature First READY** | 23.5% | 11.1% | 27.8% |
| **READY While Moshi Speaks** | **0.048%** | **0.048%** | 0.05% |
| **False `"yes"` on `"no"` rows** | **1.8%** | **1.0%** | 3.3% |
| **`choice` False `"None of these"` (`275` rows)** | **40.4%** (`fa_none`: `2.4%`) | **34.9%** (`fa_none`: `1.1%`) | 22.9% |
| **Median First-READY Delay (frames)** | 13 | 15 | 18 |

*Caller raw endpoint / first-READY breakdown by question type*: `yes_no` (`3,609` rows): **96.9%** / **80.3%**; `choice` (`991` rows): **88.9%** / **71.0%**; `score` (`782` rows): **59.5%** exact (**89.3%** within ±1) / **54.6%** exact.

### Real-Human Speech: Short-Clip Content & Vocal Emotion (Held-Out TEST)

Evaluated on `168` held-out real-human clips ([eval/RESULT_REALHUMAN_EMOTION_TEST.json](eval/RESULT_REALHUMAN_EMOTION_TEST.json)): `72` CREMA-D clips from `12` unseen test actors speaking an unseen sentence (`DFA`: *"Don't forget a jacket"*) plus `96` held-out cross-corpus **RAVDESS** clips from `16` actors (*"Kids are talking by the door"*; RAVDESS is strictly evaluation-only and never used in training), plus held-out **LibriSpeech** (`133` speaker-disjoint val clips; `130` content-filtered yielding `260` scored content questions and `130` separate negative controls). Fixed `0.5` cut, zero hand rules, last held readout at clip end (`L25`-only drop-in retains `84.2%` CREMA-D / `82.2%` RAVDESS 6-emo AUC, `76.1% / 72.8%` BA, `99.5% / 100.0%` content AUC, `0.0% / 0.0%` control FP).

| Real-Human Benchmark (Held-Out Speakers & Sentences) | Metric | Result |
|---|---|---:|
| **Content check: `"Talking about a jacket?"`** (unseen CREMA-D `DFA`) | ROC AUC / BA | **99.5%** / **93.6%** |
| **Content check: `"Talking about a door?"`** (held-out RAVDESS) | ROC AUC / BA | **100.0%** / **97.9%** |
| **LibriSpeech held-out VAL** (`130` filtered / `133` clips; `260` content + `130` ctrl) | Content AUC / Acc (`ctrl FP`) | **96.4%** / **92.7%** (`0.0%`) |
| **Speech-to-Text Bridge Retrieval** (`LibriSpeech dev-clean` `n=500` \| `AMI val` `n=200`) | Held-out R@1 (`R@5`) | **99.4%** (`100.0%`) \| **95.0%** (`98.0%`) |
| **CREMA-D TEST** (`12` unseen actors, unseen `DFA`) | 5-emo / 6-emo AUC | **82.2%** / **84.3%** |
| **CREMA-D TEST** | Emotion-vs-Neutral AUC | **88.8%** |
| **CREMA-D TEST** | 6-emo yes/no BA (`0.5` cut) / 6-way top-1 | **78.3%** / **55.6%** |
| **CREMA-D TEST** (`0–5` CORAL upset score) | Angry vs. Neutral mean | **1.85 vs. 0.14** *(monotonic all 6)* |
| **RAVDESS Cross-Corpus TEST** *(never trained on)* | 5-emo / 6-emo AUC | **83.0%** / **82.4%** *(83.2% at READY)* |
| **RAVDESS Cross-Corpus TEST** | Emotion-vs-Neutral AUC | **88.8%** *(89.3% at READY)* |
| **RAVDESS Cross-Corpus TEST** | 6-emo yes/no BA (`0.5` cut) / 6-way top-1 | **73.7%** *(73.6% at READY)* / **50.0%** *(53.7% READY)* |
| **RAVDESS Cross-Corpus TEST** (`0–5` CORAL upset score) | Angry / Disgusted vs. Neutral | **1.77 / 1.24 vs. 0.08** |
| **Unrelated support negative controls** (`human` / `refund`) | CREMA-D \| RAVDESS false `"yes"` | **0.0% / 0.0%** \| **0.0% / 0.0%** |

*Isolated-clip readiness note:* On short isolated emotion clips without surrounding dialogue context, `77/432` CREMA-D and `34/576` RAVDESS checks remain `DEFER` through clip end and use the held end-of-clip readout.

### Head-to-Head Comparison: 168 Real-Human Emotion & Word Clips (Same NVIDIA L4 GPU)

Head-to-head benchmark on the exact 168 real-human clips (`72` CREMA-D clips from `12` unseen test actors on sentence `DFA` plus `96` held-out RAVDESS clips from `16` actors; 11 questions: 6 emotions, 2 unrelated support controls, 2 content checks, and 0–5 upset score), raw `0.5` cut (competitors on NVIDIA L4 `bf16` / `distil-whisper` `fp16`; LiveJev `fp32` accuracy + standalone L4 `bf16` Turbo latency measured on the pre-alignment checkpoint with identical architecture and static CUDA graphs; [eval/RESULT_COMPETITOR_REALHUMAN_168.json](eval/RESULT_COMPETITOR_REALHUMAN_168.json)):

| Model (Active Params, License) | Mode & L4 Latency (med, `bf16`) | CREMA-D 6-emo AUC / BA | RAVDESS 6-emo AUC / BA | RAVDESS 5-vs-NEU AUC | RAVDESS Controls FP (`hum` / `ref`) | RAVDESS Upset 0–5 (`ANG` / `NEU`) | Content AUC (`jkt` / `door`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **LiveJev** (`0.40B`*, Apache-2.0) | **80 ms stream: `7.04 ms`** (`10Q`, Turbo) | **84.3% / 78.3%** | **82.4% / 73.7%** | 88.8% *(89.3% rdy)* | **0.0% / 0.0%** | **1.77 / 0.08** | **99.5% / 100.0%** |
| Qwen-Audio-3.1-Jev-Tiny (`0.93B`, CC-BY-NC-SA) | 160 ms stream: `731.8 ms` (`11Q`) | 49.1% / 49.0% | 49.9% / 50.6% | 39.9% | 53.1% / 47.9% | 3.88 / 4.18 *(inv.)* | 32.0% / 64.1% |
| Qwen-Audio-3.1-Jev-Tiny (`0.93B`, CC-BY-NC-SA) | Complete clip: `1737.0 ms` (`11Q`) | 92.5% / 74.0% | 92.0% / 76.8% | 97.7% | 90.6% / 32.3% | 4.64 / 4.70 *(inv.)* | 100.0% / 94.9% |
| AudioJev (`4.70B`, Qwen Research NC) | Complete clip: `564.5 ms` (`11Q`) | 81.1% / 58.3% | 78.2% / 57.6% | 91.4% | 0.0% / 0.0% | 1.37 / 0.24 | 100.0% / 100.0% |
| DuplexJev-4B-Para (`4.22B`, CC-BY-NC) | Complete clip: `277.4 ms` (`11Q`) | 79.1%† / 70.4%† | 82.3% / 68.2% | 88.9% | 0.0% / 0.0% | 4.92 / 1.00 | 100.0% / 100.0% |
| Laya (`0.59B`, Apache-2.0)‡ | ASR+text: `120.2 ms` (`11Q`) | 55.7% / 50.0% | 49.3% / 50.0% | 48.1% | 0.0% / 0.0% | 1.59 / 1.59 *(flat)* | 100.0% / 100.0% |
| Vega-U 0.8B (`0.93B`, Apache-2.0)‡ | `decide_audio`: `180.0 ms` (`11Q`) | 50.0% / 50.0% | 49.0% / 50.0% | 48.8% | 0.0% / 0.0% | 1.22 / 1.22 *(flat)* | 100.0% / 100.0% |
| Vega-U 4B (`4.39B`, Apache-2.0)‡ | `decide_audio`: `558.3 ms` (`11Q`) | 50.0% / 50.0% | 48.9% / 50.0% | 48.8% | 0.0% / 0.0% | 1.61 / 1.61 *(flat)* | 100.0% / 100.0% |

- **Takeaway**: LiveJev (`24.71M` delta / `0.40B` active, `80 ms` streaming, Apache-2.0) **matches or exceeds both `4.22B` offline `DuplexJev-4B-Para` and `4.70B` offline `AudioJev` on 6-emotion AUC and `0.5`-cut balanced accuracy across both corpora** (`84.3% / 78.3%` CREMA-D, `82.4% / 73.7%` RAVDESS; `0.0% / 0.0%` control FPs; offline `0.93B` `Qwen-Audio-3.1-Jev-Tiny` achieves higher raw emotion AUC at `92.5% / 92.0%`, while at the `0.5` threshold it returns `90.6%` RAVDESS human-representative control FPs, `90.3%` on CREMA-D, and inverted upset scores), while closing the short-clip lexical gap (`99.5% / 100.0%` `"jacket"` / `"door"` AUC). In the tested `160 ms` `<decide_streaming>` mode (described in its paper as trained for VAD/SNR), `Qwen-Audio-3.1-Jev-Tiny` achieved `49.1%` CREMA-D / `49.9%` RAVDESS AUC at `731.8 ms`, whereas LiveJev streams every `80 ms` (`7.04 ms` `bf16` / `6.04 ms` `int8wo` standalone on L4 using static CUDA graphs, excluding Moshi, pre-alignment checkpoint). Against Apache-2.0 ASR+text pipelines (**Laya** and **Vega-U 0.8B/4B**), those models score `100.0% / 100.0%` on spoken words but lose vocal prosody completely (`50.0%` BA, flat upset scores).
- *Provenance & latency caveats*: \*LiveJev activates `402.2M` params per streaming event (`377.5M` frozen Qwen3 layers `4–27` + `24.71M` trained delta; `620.5M` total loaded incl. setup-only `embed_tokens` + layers `0–3`); `7.04 ms` is standalone L4 Turbo `bf16` active-event median for `Q=10` (idle `0.47 ms`, amortized `1.65 ms`; `int8wo` `6.04 ms` / `1.49 ms`, excluding Moshi). †`DuplexJev-4B-Para` includes CREMA-D in training (RAVDESS held out); `AudioJev` SFT excludes emotion corpora; `Qwen-Audio-3.1-Jev-Tiny` base SFT mix is not exhaustively listed; LiveJev uses disjoint CREMA-D actors/sentence `DFA` and held-out RAVDESS. ‡`vegaml 0.20.8` `decide_audio()` runs `distil-whisper/distil-small.en` into `Qwen3.5-0.8B`/`4B`, and `Laya` (`0.6.0`) runs on identical transcripts (`31.8 ms` text-only 11Q).

### Head-to-Head Comparison: 600-Clip Non-Emotion Spoken Intent (`MINDS-14` + `SLURP` Test, Held-Out Real Audio)

Evaluated on `600` real-human non-emotion English clips on the same NVIDIA L4 GPU (`bf16`): `294` **MINDS-14** banking prompts (`14` intents, `21`/intent, `CC-BY-4.0`, `882` Noul rows) and `306` **SLURP** official test smart-assistant commands (`18` scenarios, `17`/scenario, audio `CC-BY-NC-4.0` / text `CC-BY-4.0`, `918` Noul rows; `distil-whisper/distil-small.en` WER `22.4%` MINDS-14 / `29.3%` SLURP). All models receive identical clips, shuffled option orders, and wording. Original real-human MINDS-14 and SLURP recordings were never used in training, however the multi-accent synthetic caller TTS pool (`5,258` clips, Kyutai TTS) included `27` MINDS-14-derived synthetic texts (`4` exact transcript matches with MINDS-14 eval) and MASSIVE-derived synthetic texts (`2` exact transcript matches with SLURP eval); excluding those exact matches yields `225/290` (`77.6%`) MINDS-14 Choice and `34.2%` SLURP Choice. These sensitivity checks do not establish strict dataset-level zero-shot transfer ([eval/RESULT_NONEMO_600.json](eval/RESULT_NONEMO_600.json)):

| Model (Params, License) | 4Q L4 Lat. (med) | MINDS-14 Choice (14-way) | MINDS-14 Noul BA / AUC (Hard) | SLURP Choice (18-way) | SLURP Noul BA / AUC (Hard) | Exposure |
|---|---:|---:|---:|---:|---:|---|
| **LiveJev** (`0.40B`*, Apache-2.0) | `73.3 ms`* | **77.9%** | **86.1% / 93.1%** (`90.7%`) | **34.3%** | **61.0% / 73.8%** (`72.1%`)† | Synth text overlap§ |
| *LiveJev w/o option-aware prefix (ablation)* | `54.7 ms`* | 66.3% | 86.1% / 93.1% (`90.7%`) | 24.8% | 61.0% / 73.8% (`72.1%`) | Synth text overlap§ |
| Qwen-Audio-3.1-Jev-Tiny (`0.93B`, NC-SA) | `1713.9 ms` | 42.5% | 51.1% / 80.6% (`77.5%`) | 32.0% | 54.9% / 67.4% (`61.0%`) | Unverified |
| Laya (`0.59B`, Apache-2.0, ASR+text) | `124.4 ms` | 93.2% | 89.9% / 95.6% (`93.4%`) | 56.2% | 65.8% / 83.2% (`77.7%`) | Possibly in-train |
| Vega-U 0.8B (`0.93B`, Apache-2.0, `decide_audio`) | `124.6 ms` | 87.1% | 88.0% / 95.6% (`93.7%`) | 45.8% | 68.3% / 79.0% (`76.7%`) | Possibly in-train |
| Vega-U 4B (`4.39B`, Apache-2.0, `decide_audio`) | `297.5 ms` | 95.9% | 89.3% / 96.9% (`95.8%`) | 44.4% | 71.9% / 84.9% (`79.1%`) | Possibly in-train |
| DuplexJev-4B-Para (`4.22B`, CC-BY-NC) | `154.4 ms` | 95.9% | 89.5% / 96.1% (`94.5%`) | 69.9% | 76.6% / 84.8% (`79.6%`) | Not listed |
| AudioJev (`4.70B`, Qwen Research NC) | `224.4 ms` | 98.3% | 89.1% / 98.1% (`97.0%`) | 80.7%‡ | 84.0% / 92.8% (`89.1%`)‡ | Zero-shot / SLURP‡ |

- **Takeaway**: The option-aware choice prefix adds **`+11.6` pts** on MINDS-14 Choice (`66.3% -> 77.9%`, 95% paired CI `+6.8..+16.7`) and **`+9.5` pts** on SLURP Choice (`24.8% -> 34.3%`, CI `+4.6..+14.7`). On held-out real-human audio, LiveJev **outperforms `0.93B` `Qwen-Audio-3.1-Jev-Tiny` across every metric on both corpora** and sits within **`3.8` pts** on MINDS-14 `Noul` of `Laya` (`89.9%` BA) and `4.39B` `Vega-U 4B` (`96.9%` AUC), while trailing `4B` offline models and ASR+text cascades (`87.1%–98.3%`) on 14-way MINDS-14 Choice and across all metrics on 18-scenario SLURP commands (`Laya` `56.2% / 65.8% / 83.2%`, `Vega-U` `44.4–45.8% / 68.3–71.9% / 79.0–84.9%`, `DuplexJev` `69.9%`, and SLURP-trained `AudioJev` `80.7%`).
- *Notes*: \*Offline clip-batch `forward_call` over 4Q (`73.3 ms`; `+295.3 ms` amortized Moshi extraction), distinct from LiveJev's `7.04 ms` standalone streaming active-event latency (pre-alignment checkpoint). †At first `READY` during the `1.2 s` post-utterance hold (`15` appended silent frames starting at utterance end, which cannot establish pre-utterance-end detection): MINDS-14 reaches `77.5%` Choice (`99.7%` cov) / `85.4%` BA / `92.5%` AUC (`94.2%` cov); SLURP reaches `33.6%` Choice (`37.9%` cov; `116/306`, `39` correct vs. `105/306` at final hold) / **`65.0%` BA** / **`78.3%` AUC** (`29.2%` cov). §`27` MINDS-14-derived and MASSIVE-derived synthetic texts appeared in the multi-accent caller TTS pool (`4` MINDS-14 and `2` SLURP exact transcript matches; excluding them gives `77.6%` and `34.2%` Choice; real-human audio never trained on). ‡`AudioJev` includes SLURP official-train audio in SFT (in-domain trained; test recordings unseen).

---

## 4. Quickstart

```bash
pip install -r requirements.txt
```

Run the sample call in your terminal (saved hidden states captured from Moshi during a scripted call with a fictional bank; 5 caller and 5 agent questions), or launch the interactive local browser app to scrub the call and test **your own custom questions** on CPU or Apple Silicon (Moshi 7B runs separately to extract hidden states for live audio; no GPU or Moshi install is needed for the saved-state sample call):

```bash
python examples/quickstart.py    # terminal output
python examples/demo_app.py      # interactive browser UI at http://127.0.0.1:8765
```

In your own code, `YesNoStream` for binary questions or `DecisionStream` for mixed `yes_no`, `choice` (automatically using the **Option-Aware Choice Prefix**), and `score` questions:

```python
from livejev import load_pretrained, DecisionStream

model, tok, norm = load_pretrained("aj4700/LiveJev", device="cuda")   # or "cpu"
stream = DecisionStream(model, tok, [
    "Is the caller asking for a refund?",
    "Does the caller sound angry?",
    "Did the agent promise a refund?",
    {"question": "What is the caller asking about?", "q_type": "choice",
     "options": ["Account balance", "Freeze card", "Pay bill", "None of these"]},
], norm, turbo=True)            # NVIDIA GPU static CUDA-graph ring-KV (~7.04 ms bf16, or quantize="int8wo" for 6.04 ms on L4)

for frame in moshi_states:      # one frame per 80 ms, shape [2, 4096]: Moshi block 25, then final norm ("32")
    out = stream.step(frame)    # dict: probs, pred, p_ready, fired
    # read out["probs"][i] / out["pred"][i] while out["p_ready"][i] >= 0.5; below that the model is deferring
```

**Input.** Raw hidden states of `kyutai/moshiko-pytorch-bf16` at block 25 and final norm (`tap_layers: [25, 32]` in `config.json`), one frame per 80 ms (optional early acoustic tap `L08+L12` is also supported; `L25`-only drop-in retains `84.2%` CREMA-D / `82.2%` RAVDESS 6-emotion AUC within `0.1–0.2` pts on the 168-clip real-human test). The helper applies the z-score normalizer. A Moshi state extractor is not included; the sample call under `examples/` in the model repo (`aj4700/LiveJev`) shows the expected format.

### Repository Layout

- `livejev/model.py`: `UnifiedLiveJev`, `StreamingUnifiedLiveJev`, `StaticRingKVCache`, `StateActivityGate`, `PlatonicBridge`, `DecisionDeferralHead` (with 3-pathway causal `ProsodyBranch`), `TaskMoELoRALinear`, `format_choice_prefix`, `format_question_prefix`, `prepare_questions`
- `livejev/turbo.py`: `TurboStreamingLiveJev` (fused QKV/GateUp + fused Q/V LoRA + zero-copy GQA SDPA + Dual Static CUDA Graphs + optional `torchao` `int8wo`), `EdgeTurboStreamingLiveJev`, `FastHeadRunner`, `FusedQwen3EventRunner`, `MlxQwen3EventRunner`
- `livejev/inference.py`: `load_pretrained`, `DecisionStream`, `YesNoStream`, `Normalizer`
- `examples/quickstart.py`: End-to-end streaming inference example on a sample call (CLI)
- `examples/demo_app.py`: Zero-GPU interactive local browser UI (`localhost:8765`) to play/scrub the sample call and run custom plain-English questions (`yes_no`, `choice` with your own options, or `0–5` `score`); includes a 14-option caller-topic preset
- `paper/`: 9-page Technical Report ([LiveJev.pdf](paper/LiveJev.pdf), [main.tex](paper/main.tex))
- `docs/`: Project site ([index.html](docs/index.html)) & Architecture diagram ([PNG](docs/livejev_architecture.png), [SVG](docs/livejev_architecture.svg), [PDF](docs/livejev_architecture.pdf))
- `eval/`: Raw verified metrics: agent-side held-out re-test ([RESULT_AGENT_RETEST.json](eval/RESULT_AGENT_RETEST.json)), 168-clip real-human emotion/content test ([RESULT_REALHUMAN_EMOTION_TEST.json](eval/RESULT_REALHUMAN_EMOTION_TEST.json)), 168-clip Audio-Jev & ASR+text head-to-head benchmark ([RESULT_COMPETITOR_REALHUMAN_168.json](eval/RESULT_COMPETITOR_REALHUMAN_168.json)), 600-clip MINDS-14 & SLURP non-emotion benchmark ([RESULT_NONEMO_600.json](eval/RESULT_NONEMO_600.json)), and standalone L4 GPU latency benchmarks ([RESULT_L4_STANDALONE_SPEED.json](eval/RESULT_L4_STANDALONE_SPEED.json))
- `docs/assets/`: 58-second demo reel ([LiveJev_Launch_Reel.mp4](docs/assets/LiveJev_Launch_Reel.mp4)), the vocal-tone clip ([LiveJev_Emotion_Demo.mp4](docs/assets/LiveJev_Emotion_Demo.mp4), CREMA-D audio under ODbL 1.0), the reel thumbnail ([LiveJev_thumbnail.jpg](docs/assets/LiveJev_thumbnail.jpg)), and animated preview ([LiveJev_demo.gif](docs/assets/LiveJev_demo.gif))
- `docs/assets/social/`: an alternate 63-second reel and three short portrait clips with captions (refund, tone, topics). The tone audio in the alternate reel and the tone clip is CREMA-D (ODbL 1.0)

---

## 5. Technical Report, Disclaimers & Citation

- **Technical Report**: [paper/LiveJev.pdf](paper/LiveJev.pdf)
- **Dataset Provenance**: [DATASET_CARD.md](DATASET_CARD.md)
- **Disclaimers & Limitations**: [DISCLAIMERS.md](DISCLAIMERS.md)
- **Licensing & Attributions**: Code and weights are licensed under **Apache License 2.0** ([LICENSE](LICENSE)); demo video audio (paid non-beta ElevenLabs narration/SFX and CREMA-D unseen-speaker clips under `ODbL 1.0` / `DbCL 1.0`) is separate from the Apache-2.0 code and weights license. Training uses **CREMA-D** (`ODbL 1.0` / `DbCL 1.0`, Cao et al.), **EMNS / OpenSLR SLR136** (`Apache-2.0`), **LibriSpeech** (`CC-BY-4.0`), **AMI-IHM** (`CC-BY-4.0`), **Kyutai TTS** with **Unmute** (`CC0`) and **Kyutai** (`CC-BY-4.0`, including Alba MacKenna) voices driven by public intent/dialogue texts (including MINDS-14, Banking77, CLINC150, and MASSIVE; voice licenses do not cover source text datasets and no blanket commercial clearance is claimed over those texts), and **Qwen3-4B-Instruct-2507** (`Apache-2.0`); full attributions and non-redistribution notices are in [NOTICE](NOTICE). **RAVDESS** (`CC-BY-NC-SA`) is strictly evaluation-only and never used in training; original real-human **MINDS-14** (`CC-BY-4.0`) and **SLURP** (`CC-BY-NC-4.0` audio / `CC-BY-4.0` text) recordings were never trained on (see [DATASET_CARD.md](DATASET_CARD.md) for synthetic text overlap details).
- **References**: Full BibTeX entries for all 39 cited works are provided in [CITATIONS.bib](CITATIONS.bib).

### Citing LiveJev

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff):

```bibtex
@misc{joshi2026livejev,
  title={LiveJev: Typed Decisions About Both Speakers from the Hidden States of a Full-Duplex Speech Model},
  author={Joshi, Ayush},
  year={2026},
  howpublished={Technical Report, \url{https://github.com/aj470/LiveJev}}
}
```
