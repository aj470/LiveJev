# Dataset Card: LiveJev

This document summarizes the private training, validation, and held-out evaluation corpora used to train and verify **LiveJev**. Publicly released artifacts under Apache-2.0 are the inference code, trained model delta weights (`model_delta.safetensors`), feature normalizer (`normalizer.safetensors`), model configuration (`config.json`), a captured example call (`harbor_bank_call.safetensors` / `.json`), and aggregate evaluation JSONs. Raw third-party real-human audio corpora and synthetic training audio/QA hidden-state shards are restricted and **not** redistributed.

---

## 1. Overview

LiveJev is trained across six balanced streams of **Moshi 7B** (`kyutai/moshiko-pytorch-bf16`) hidden states (transformer block `25` + final normalized output `"32"`, plus optional early acoustic tap `L08+L12` for prosody, tapped at `12.5 Hz` / `80 ms` frames) sharing one identical z-score normalizer (`normalizer.safetensors`):

1. **Agent-Side Corpus**: Dictated Moshi speech monitoring (`yes_no` commitments, actions, compliance; re-test strictly topic-, script-, wording-, and voice-disjoint)
2. **Caller Multi-Turn Local Corpus**: Synthetic customer-service dialogues (`yes_no`, `choice`, CORAL `score`)
3. **Multi-Accent Synthetic Caller Pool**: Broad multi-domain caller utterances (`yes_no`, `choice`, `score`, flat-TTS emotion rows removed), synthesized via **Kyutai TTS** using **Unmute CC0 voice donations** and **Kyutai CC-BY-4.0 voices** (including **Alba MacKenna**, `CC-BY-4.0`), driven by public intent/dialogue source texts including **MINDS-14** (`CC-BY-4.0`), **Banking77**, **CLINC150**, and **MASSIVE** (derived from SLURP)
4. **Real-Human Vocal Emotion Corpora**: CREMA-D (`64` train actors, `ODbL 1.0`) + EMNS (`Apache-2.0`)
5. **Real-Human Everyday Content Corpus**: LibriSpeech (`train.clean.100` + `train.other.500`, `CC-BY-4.0`)
6. **Speech-to-Text Alignment & Open-Domain QA Corpus**: LibriSpeech `train-clean-100` (`CC-BY-4.0`) + **AMI-IHM** (`CC-BY-4.0`, Edinburgh CSTR AMI Meeting Corpus, Individual Headset Microphone), with open-domain `yes_no` and `3–18`-way `choice` QA synthesized by `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`)

---

## 2. Corpus Splits & Statistics

**Split isolation summary:**
- **Real-human corpora**: CREMA-D, LibriSpeech, and AMI-IHM use separate speaker IDs across train/val/test (`0` shared speakers, `0` shared clips). EMNS (OpenSLR SLR136) is a single-speaker corpus whose `444` training and `47` validation clips have distinct utterance IDs (`1` shared speaker, `0` shared clips).
- **Agent re-test** (`173` calls): strictly topic-, script-, wording-, and voice-disjoint from training.
- **Agent train/val** (`1,780 / 106` calls): clip-disjoint, but share `493` of `566` validation question strings and `4` synthetic voices.
- **Caller synthetic train/val** (`3,190 / 283` clips): zero shared clip IDs, but all `29` validation question templates occur in training and synthetic TTS voices are reused.

### A. Agent-Side Corpus

| Split | Calls | Topics | Planned Rows | All-Pairs Rows | Notes |
|---|---:|---:|---:|---:|---|
| **Train** | 1,780 | 1,081 | 32,968 *(scheduled)* | - | Dictated Moshi calls + Kokoro TTS caller voices |
| **Validation (VAL)** | 106 | 94 | 1,464 (`386` yes / `1,078` no) | 3,793 | Clip-disjoint from train, but shares `493/566` val question strings and `4` synthetic voices |
| **Held-Out Re-Test** | 173 | 85 | 1,886 (`307` yes / `1,579` no) | 5,129 | Strictly topic-, script-, wording-, and voice-disjoint from train; `48` cross-talk calls; previously scored by earlier checkpoints |

### B. Caller Customer-Support & Multi-Accent Corpora

| Corpus / Split | Unique Clips | Rows | License / Origin |
|---|---:|---:|---|
| **Caller Local Train** | 3,190 | 44,492 (`29,963` yn / `8,302` ch / `6,227` sc) | Own synthetic scripts + Kokoro TTS (`Apache-2.0`) |
| **Caller Local Validation (VAL)** | 283 | 5,382 (`3,609` yn / `991` ch / `782` sc) | Zero shared clip IDs with train, but all `29` val question templates occur in train and TTS voices are reused (validation only; no held-out caller support test set) |
| **Multi-Accent Synthetic Caller Pool** | 5,258 | 26,514 *(non-emotion rows only)* | Kyutai TTS with Unmute `CC0-1.0` voice donations & Kyutai `CC-BY-4.0` voices (incl. Alba MacKenna, `CC-BY-4.0`), driven by public texts incl. MINDS-14 (`CC-BY-4.0`), Banking77, CLINC150, and MASSIVE (derived from SLURP); `5,315` flat-TTS emotion rows stripped. Voice licenses do not cover source texts; no blanket commercial clearance claimed over source texts. |

### C. Real-Human Speech Corpora (Vocal Emotion, Content, Alignment & Open-Domain QA)

| Dataset | Train | Held-Out VAL | Held-Out TEST | License & Isolation Guard |
|---|---:|---:|---:|---|
| **CREMA-D** | `4,845` clips (`64` actors) | `1,064` clips (`14` actors) | `72` clips (`12` unseen actors, unseen sentence `DFA`) | `ODbL 1.0` / `DbCL 1.0`. All `13` test actors (`1,065` clips) and ALL `DFA` clips (`468`) strictly excluded from train & val. |
| **EMNS (OpenSLR SLR136)** | `444` clips | `47` clips | - | `Apache-2.0`. Single-speaker expressive corpus (`1` shared speaker, `0` shared utterance IDs across train/val; `emotion` + `0–10` intensity). |
| **LibriSpeech** (content) | `2,360` clips (`1,690` clean + `670` other) | `133` clips *(speaker-disjoint; `130` filtered)* | - | `CC-BY-4.0` (`clean.100` + `other.500` + `val.clean`). Short `1.8–6.5 s` clips; `130` of `133` val clips pass the content-word filter, yielding `260` scored content questions and `130` separate negative controls. |
| **LibriSpeech `train-clean-100` + `dev-clean`** (alignment / open QA) | `3,823` clips | `500` clips | - | `CC-BY-4.0`. Paired with frozen `Qwen3-Embedding-0.6B` transcript vectors for speech-to-text bridge alignment and `Qwen3-4B-Instruct-2507` (`Apache-2.0`) open-domain QA synthesis. |
| **AMI-IHM** (`edinburghcstr/ami`, alignment / open QA) | `8,000` clips | `200` clips | - | `CC-BY-4.0`. Real-human meeting utterances (Individual Headset Microphone); combined alignment pool totals `11,823` train / `700` val clips (`217,185` Moshi events) and `67,777` train / `3,079` val open-domain QA rows (`46,864` train `yes_no`, `20,913` train `choice` with `K = 3..18` options, including `9,603` rows with `K >= 10`). |
| **RAVDESS** | **0 (never trained)** | **0** | **`96` clips** (`16` actors) | `CC-BY-NC-SA-4.0`. **Strictly evaluation-only** and never used in training; cross-corpus vocal emotion & content benchmark. |
| **MINDS-14** (`en-US` / `en-GB` / `en-AU`) | **0 real audio** *(27 synth texts in caller pool)* | **0** | **`294` clips** (`14` banking intents, `21`/intent) | `CC-BY-4.0`. Original real-human recordings never trained on, but the multi-accent caller TTS pool included `27` MINDS-14-derived synthetic texts (`4` exact transcript matches; excluding them yields `225/290 = 77.6%` vs. `77.9%` full). Does not establish strict dataset-level zero-shot transfer. |
| **SLURP** (official `test` split) | **0 real audio** *(MASSIVE synth texts in caller pool)* | **0** | **`306` clips** (`18` scenarios, `17`/scenario) | Audio `CC-BY-NC-4.0`, text `CC-BY-4.0`. Original real-human recordings never trained on, but the multi-accent caller TTS pool included MASSIVE-derived synthetic texts (MASSIVE is derived from SLURP; `2` exact transcript matches; excluding them yields `34.2%` vs. `34.3%` full). Does not establish strict dataset-level zero-shot transfer. |

---

## 3. Data Provenance & Labeling Methodology

1. **Speech & Hidden-State Generation**:
   - All clips and dialogues are passed through frozen `kyutai/moshiko-pytorch-bf16` at `12.5 Hz`, tapping block `25` (0-indexed) and final normalized output (`"32"`), plus optional early acoustic blocks `8` and `12` (`L08+L12`) for the prosody branch (trained with 25% early-tap modality dropout; `L25`-only drop-in stays within `0.1–0.2` pts on 6-emotion AUC across the 168-clip real-human test).
   - Of the `2,984` captured EMNS and LibriSpeech content clips across training and validation, `726` (`24.3%`) followed a dictated Moshi greeting and `2,258` were standalone (`684` with a greeting and `2,120` without in training), matching both short-clip and live full-duplex regimes.
2. **Speech-to-Text Bridge Alignment & Open-Domain QA Synthesis**:
   - **Alignment**: `11,823` train / `700` val `CC-BY-4.0` utterances (`3,823` LibriSpeech `train-clean-100` + `8,000` AMI-IHM train; `500` LibriSpeech `dev-clean` + `200` AMI-IHM val) are encoded through frozen `Qwen/Qwen3-Embedding-0.6B` to align the linear bridge and LoRA experts via symmetric in-batch InfoNCE + cosine/MSE distillation (`LibriSpeech dev-clean` R@1 `43.2% -> 99.4%`, R@5 `100.0%`; `AMI val` R@1 `42.5% -> 95.0%`, R@5 `98.0%`).
   - **Open-Domain QA**: `Qwen/Qwen3-4B-Instruct-2507` (`Apache-2.0`) synthesizes `67,777` train (`46,864` `yes_no`, `20,913` `choice` with `K = 3..18`, `7,295` with `"None of these"` / `13,618` without) and `3,079` val QA rows from the LibriSpeech + AMI-IHM transcripts (separate from the multi-accent caller TTS pool noted above).
3. **Supervision & Calibration**:
   - **Agent & Caller Customer-Support**: Offline text-teacher labels (`yes_no`, `choice`, CORAL `score`), Whisper word alignment (`wend`), and Moshi speaking masks (`6`-frame dilation used only for offline target placement and scoring, never at inference).
   - **Real-Human Emotion (CREMA-D + EMNS)**: Paraphrased `yes_no` vocal-emotion questions (8 wordings/emotion), 6-way emotion `choice` (plus `"None of these"` variants), intensity-mapped `0–5` CORAL upset `score` (from CREMA-D `LO/MD/HI` and EMNS `0–10` level), non-test sentence content `yes_no`, and **24 diverse customer-support negative control templates** (`refund`, `human agent`, `cancel`, `password`, etc. = `NO`), trained with Brier proper-scoring calibration (`0.20`), auxiliary alignment regularization (`0.20`), and option-aware choice prefixes.

---

## 4. License & Attribution

- Original code, weights, normalizer, configuration, example call, aggregate evaluation JSONs, documentation, and schemas in this release are licensed under **Apache License 2.0**.
- Training datasets, TTS engines/voices, and synthetic teachers remain under their respective upstream licenses: **Kyutai Moshi** (`CC-BY-4.0`), **Kokoro TTS** (`Apache-2.0`), **Kyutai TTS** with **Unmute** (`CC0-1.0`) voice donations and **Kyutai** (`CC-BY-4.0`, including **Alba MacKenna**) voices, **EMNS** (`Apache-2.0`), **LibriSpeech** (`CC-BY-4.0`), **AMI-IHM** (`CC-BY-4.0`), **Qwen3-4B-Instruct-2507** (`Apache-2.0`), and **CREMA-D** (`ODbL 1.0` / `DbCL 1.0`, see [NOTICE](NOTICE) for full citations). The multi-accent synthetic caller pool was synthesized from public intent/dialogue source texts including **MINDS-14** (`CC-BY-4.0`), **Banking77**, **CLINC150**, and **MASSIVE** (derived from SLURP); speech engine and voice licenses do **not** cover those underlying source text datasets, and no blanket commercial clearance is claimed over them.
- Raw third-party audio corpora and synthetic training audio/QA hidden-state shards are kept private and are never redistributed. Demo video audio (paid non-beta ElevenLabs narration/SFX and short illustrative unseen-actor **CREMA-D** excerpts inside `docs/assets/LiveJev_Emotion_Demo.mp4`, `docs/assets/LiveJev_Launch_Reel.mp4`, `docs/assets/social/LiveJev_Reel_Social.mp4`, and `docs/assets/social/LiveJev_Clip2_Tone.mp4`, included under **CREMA-D**'s `ODbL 1.0 / DbCL 1.0` terms with attribution in [NOTICE](NOTICE)) is explicitly separate from the Apache-2.0 code and weights license.
- **RAVDESS** (`CC-BY-NC-SA-4.0`) is strictly evaluation-only and was never used in training. Original real-human **MINDS-14** (`CC-BY-4.0`) and **SLURP** (`CC-BY-NC-4.0` audio / `CC-BY-4.0` text) recordings were never used in training, though synthetic texts derived from MINDS-14 and MASSIVE appeared in the multi-accent caller TTS training pool as disclosed above.
