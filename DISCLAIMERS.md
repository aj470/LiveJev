# Disclaimers & Known Limitations: LiveJev

> **Experimental Research Software & Weights**: LiveJev is an experimental research prototype. It is **not** a production decision engine and must not be deployed autonomously in high-stakes or safety-critical settings.

---

## 1. Safety & Appropriate Use

- **No Autonomous Safety-Critical Decisions**: Do **not** use LiveJev without human oversight for medical, legal, financial, emergency, compliance, or contractual authorization decisions.
- **`READY` Does Not Guarantee Correctness**: A high `P(READY) >= 0.5` signal indicates only that the temporal head estimates sufficient conversational/turn evidence has accrued, it does **not** certify factual accuracy or semantic correctness of the predicted answer (`yes_no`, `choice`, or `score`).
- **Research Release, Not a Product**: This repository and its companion model weights are a research release. Any redistribution or deployment should account for all upstream license obligations ([NOTICE](NOTICE)) and the limitations below.

---

## 2. Measured Accuracy & Calibration Limitations

1. **Many-Way Non-Emotion Spoken Intent Gap & Synthetic Text Overlap (`MINDS-14` & `SLURP` Test)**:
   - On the 600-clip non-emotion benchmark (`eval/RESULT_NONEMO_600.json`), LiveJev improves sharply from its option-aware choice prefix (`+11.6` pts on MINDS-14 14-way Choice to **`77.9%`**, `+9.5` pts on SLURP 18-way Choice to **`34.3%`**), outperforms `0.93B` `Qwen-Audio-3.1-Jev-Tiny` on every metric across both corpora, and sits within `3.8` pts on MINDS-14 `Noul` of `Laya` (`89.9%` BA) and `4.39B` `Vega-U 4B` (`96.9%` AUC).
   - **Synthetic text overlap disclosure**: Original real-human MINDS-14 and SLURP recordings were never used in training, however the multi-accent synthetic caller TTS pool (`5,258` clips, Kyutai TTS) included `27` synthetic utterances derived from MINDS-14 text (`4` exact transcript matches with the 294-clip MINDS-14 eval set) and MASSIVE-derived synthetic utterances (MASSIVE is derived from SLURP; `2` exact transcript matches with the 306-clip SLURP eval set). Excluding those exact matches yields `225/290` (`77.6%`) on MINDS-14 Choice and `34.2%` on SLURP Choice (vs. `229/294 = 77.9%` and `105/306 = 34.3%` full). These sensitivity checks do not establish strict dataset-level zero-shot transfer.
   - LiveJev **trails** `4B` offline audio models and Apache-2.0 ASR+text pipelines (`Laya`, `Vega-U`) on 14-way MINDS-14 Choice (`77.9%` vs. `87.1%–98.3%`) and across all metrics on short 2–5 s far-field/headset SLURP smart-assistant commands (`34.3%` Choice / `61.0%` Noul BA / `73.8%` Noul AUC vs. `44.4%–80.7%` Choice / `65.8%–84.0%` BA / `79.0%–92.8%` AUC; `distil-whisper` WER `29.3%`). If an application only needs offline complete-clip routing over 14–18 text-like intents without streaming or vocal prosody, an ASR+text cascade or 4B offline audio model is more accurate today.
   - On short isolated SLURP commands without dialogue context, only `37.9%` of Choice (`116/306`, `39` correct vs. `105/306` at final hold) and `29.2%` of Noul queries cross `READY` during the `1.2 s` post-utterance hold (`15` appended silent frames starting at utterance end, which cannot establish pre-utterance-end detection; on covered first-READY rows, SLURP Noul rises to `65.0%` BA / `78.3%` AUC).
2. **Caller Customer-Support Results Are Validation Only & Share Question Templates**:
   - There is no held-out caller customer-support test set; multi-turn caller support metrics come from the validation split (`283` clips, `5,382` rows), which was used for checkpoint selection. While caller train/val (`3,190 / 283` clips) have zero shared clip IDs, all `29` validation question templates occur in training and synthetic TTS voices are reused.
3. **Agent Re-Test Is Not a Fresh Blind Test & Agent Train/Val Overlap**:
   - The `173`-call agent re-test (`1,886` planned rows, `307` `yes` / `1,579` `no`) is strictly topic-, script-, wording-, and voice-disjoint from training, but was previously scored by earlier checkpoints whose results informed later design choices. It also contains `307` `yes` rows (below a 600-yes fresh-render target). Separately, agent train/val (`1,780 / 106` calls) are clip-disjoint but share `493` of `566` validation question strings and `4` synthetic voices.
4. **Remaining `choice` `"None of these"` Over-Prediction (`40.4%` raw / `34.9%` matched)**:
   - On `275` applicable caller `choice` VAL rows under raw `0.5` / argmax scoring, the model falsely selects `"None of these"` **40.4%** of the time (**34.9%** under matched 3-frame hold scoring), with very low `false_answer_on_none` (**2.4%** raw / **1.1%** matched). Applications requiring multi-way intent routing should calibrate `"None of these"` margins carefully.
5. **Ordinal `score` Exact-Integer Accuracy (`59.5%`)**:
   - On `782` ordinal `score` VAL rows (`0–5` / `0–10` scales), exact-level accuracy at endpoint is **59.5%** (**54.6%** at first READY), while **within-1 accuracy (`±1`) is 89.3%**. Treat `score` predictions as coarse ordinal bands rather than exact calibrated ratings.
6. **Short Isolated Emotion Clips & `READY` Coverage**:
   - On held-out cross-corpus **RAVDESS** (`96` clips, never trained on) and unseen **CREMA-D `DFA`** (`72` clips), vocal emotion reaches `84.3%` / `82.4%` 6-emotion AUC (`78.3%` / `73.7%` BA; `83.2% / 73.6%` at `READY` on RAVDESS) with `0.0% / 0.0%` false positives on unrelated support controls across both corpora, and lexical checks reach `99.5%` `"jacket"` (`93.6%` BA) and `100.0%` `"door"` (`97.9%` BA). `SAD` remains the weakest RAVDESS emotion class (`69.8%` AUC / `61.9%` BA). On short isolated clips without dialogue context, `77/432` CREMA-D and `34/576` RAVDESS emotion checks never cross `READY` and rely on the clip-end held readout. In a preliminary check on `52` of `283` synthetic validation clips, a `0.64 s` caller-silence trigger built on LiveJev's own caller-activity gate performed comparably to the learned `READY` signal on caller questions; a full comparison (including noisy and spontaneous human speech) remains future work (on the agent side, `READY` precedes turn end on `95.9%` of correct `"yes"` rows, which a silence trigger cannot do).
7. **Residual Premature `READY` & Flicker**:
   - Caller `premature_ready_rate` under raw `0.5` cut (zero rules) is **23.5%** (**11.1%** with 3-frame hold).
   - Agent `ready_flicker_rows` is **8.9%** on VAL (`131 / 1,464`) and **7.5%** on re-test (`141 / 1,886`); too-early READY (`>3` frames before settling word) is **6.6%** on VAL and **6.4%** on re-test.
8. **Caller Cards Re-Arm in the Gap After Moshi's Turn**:
   - In the quiet gap after Moshi stops speaking, caller-side cards can return to `READY` before the caller speaks again, and their answer can reflect what Moshi just said. Applications should read caller cards per caller turn.

---

## 3. Data, Generalization & Evaluation Controls

- **Dictated Moshi Agent Turns**: While real human speech (CREMA-D, EMNS, LibriSpeech, AMI-IHM) is included in training and real-human short clips (unseen CREMA-D actors/sentence, held-out RAVDESS, MINDS-14, and SLURP test) are verified at test time, agent turns remain dictated Moshi responses with offline text-teacher labels. Spontaneous free-running multi-minute dialogue, heavy background noise, and simultaneous barge-ins are untested.
- **Agent Primitive Coverage**: Agent-side evaluation covers `yes_no` questions only (`VAL`: `BA_end = 91.6%`, `FA_end = 3.5%`, `prec_end = 89.8%`; `re-test`: `BA_end = 90.6%`, `FA_end = 4.4%`, `prec_end = 79.0%`). Agent-side `choice` and `score` are unmeasured.
- **Autoregressive ASR+LLM Cascades & Blind Controls Untested**: While `README.md`, `eval/RESULT_COMPETITOR_REALHUMAN_168.json`, and `eval/RESULT_NONEMO_600.json` benchmark LiveJev head-to-head against both open Audio-Jev models and Apache-2.0 non-autoregressive ASR+text decision pipelines (`Laya` and `Vega-U` `0.8B`/`4B`) across 768 real-human clips (168 emotion/content + 600 non-emotion intent), autoregressive ASR+LLM prompting cascades and state-blind / question-blind ablation controls remain untested on this checkpoint.
- **Evaluation-Only & Synthetic-Text-Overlap Disclosures**: **RAVDESS** (`96` clips, `16` actors, `CC-BY-NC-SA-4.0`) is strictly evaluation-only and was never used in training. Original real-human **MINDS-14** (`CC-BY-4.0`) and **SLURP** (`CC-BY-NC-4.0` audio / `CC-BY-4.0` text) recordings were never used in training, however the multi-accent synthetic caller TTS pool (Kyutai TTS with Unmute `CC0` and Kyutai `CC-BY-4.0` voices including Alba MacKenna) drew source texts from public intent/dialogue corpora including MINDS-14, Banking77, CLINC150, and MASSIVE (derived from SLURP). Voice/engine licenses do not cover those underlying source texts, and no blanket commercial clearance is claimed over them. Demo video audio (paid non-beta ElevenLabs narration/SFX and CREMA-D unseen-speaker clips under `ODbL 1.0` / `DbCL 1.0`) is separate from the Apache-2.0 code and weights license.

---

## 4. Runtime & Benchmarking Limitations

- **Standalone Turbo GPU vs. Combined Live Loop**: The **`7.04 ms`** (`bf16`) / **`6.04 ms`** (`int8wo`) active-frame and **`0.47 ms`** idle-frame latencies on an NVIDIA L4 GPU (`TurboStreamingLiveJev`, dual static CUDA graphs, `Q=10`) were measured standalone on the **pre-alignment (earlier) checkpoint** with identical `24.71M`-parameter architecture, tensor shapes, and static CUDA graphs. Running LiveJev co-resident beside a live PyTorch Moshi 7B on one L4 GPU has not yet been benchmarked end-to-end.
- **Offline Apple Silicon Replay**: Apple M4 Pro speeds (`10.80 ms` active / `0.73 ms` idle via `mlx_fp16`, `2.10 s` for a `57.9 s` call; `21.70 ms` via `mps_fused_fp16`; `44.58 / 35.53 ms` via 4t/8t CPU FP16) were measured offline on cached hidden states on the same pre-alignment checkpoint (identical architecture and tensor shapes) and exclude Moshi itself.
- **Rejected Quantization Regimes**: `int4wo` weight-only quantization (`2.74 ms` active on L4) is intentionally excluded because it degraded lexical content AUC by `-8.6` pts and CREMA-D BA by `-1.9` pts; weight-only `fp8` (`27.18 ms` on L4) is excluded as `3.9×` slower than `bf16`.
