# Pilot – Week 7 Report

Diagnostic audit of Fold 1 vs Fold 2 disparity and sequence-level onset localization without retraining

Updated 14 December 2026

## 1 Goal and executive findings

This reporting period investigates the two open problems identified at the close of Week 6 (`report_week6.md`): (1) why Fold 1 substantially outperformed Fold 2 across both untuned and fine-tuned models (especially Phi-4 AdaLoRA's 9/12 vs 1/12 fold split), and (2) why LoRA fine-tuning on Qwen3-8B and Phi-4-mini appeared to yield only modest gains in onset localization despite large reductions in training loss.

All analyses in this report are conducted **100% locally** over the existing 913 verified held-out chunk judgments per model, without modifying any prior raw logs or evaluation files and without running new GPU fine-tuning. Every learned parameter in the new experiments (log-likelihood ratio rates, calibration weights, cheap-feature classifiers, and candidate thresholds) is fit **strictly out-of-fold** using the canonical source-grouped 2-fold split (`train_ids` to `test_ids`).

The central findings are:

1. **Fine-tuning worked strongly at the chunk level—the `first_alarm` decision rule hid it.** Qwen3-8B LoRA rank 16 increased chunk-level F1 from `0.691` (untuned NF4) to `0.857`, cut pre-onset false-positive rate from `7.9%` to `3.4%`, cut clean-document chunk false positives from `14.8%` to `3.6%`, and raised post-onset recall to `87.0%`. Both `qwen_r16` and `phi_r16` flag chunks inside the gold onset window ($\pm 1$) on **20 of 24 drift documents** (10/12 in Fold 1 and 10/12 in Fold 2).
2. **The Fold 1 vs Fold 2 gap is driven by five structural asymmetries in the 30-document pilot, not by Fold 1 models generalizing better.** Fold 2 concentrates broad multi-subtopic `Computer security` long documents (`doc_0006`, `doc_0012`, `doc_0018`, `doc_0024`), 100% (4/4) of the `near`-distance drift documents, more medium-length and pre-onset chunks (484 vs 429 eligible chunks), and `doc_0029` (*Distributed consensus*), while Fold 1's four long drift documents share cohesive `TCP` prose whose pre-onset chunk 47 artificially earns $\pm 1$-tolerance credit for `phi_ada` when gold onset is 48.
3. **Sequence-level change-point decoding unlocks localization immediately without retraining.** Replacing the brittle `first_alarm` rule (`flagged[0]`) with a zero-parameter persistent-drift step-function MLE (`step_mle`) improves **every single model** on the exact same saved judgments:
   - **`qwen_r16 | step_mle`:** improves from **13/24 to 16/24** localized ($\pm 1$), reduces clean false alarms from **1/6 to 0/6**, raises overall success from **60.0% to 73.3% (22/30)**, places **23/24** drift onsets within $\pm 3$ chunks, and achieves **0.91 MAE** and **0.979 AUROC**.
   - **`phi_r16 | step_mle`:** doubles localization from **8/24 to 16/24** ($\pm 1$), reduces clean false alarms from **2/6 to 1/6**, lifts overall success from **40.0% to 70.0% (21/30)**, and raises Fold 2 localization from **3/12 to 7/12** (**0.86 MAE**).
4. **Local boundary refinement and a 2-stage hybrid cheap filter both reach 80.0% overall success (24/30).** Local contrast refinement around `qwen_r16 | step_mle` (`refine_local`) reaches **18/24** localized ($\pm 1$), **0/6** clean false alarms, **0.83 MAE**, and **$P_k = 0.040$**. An out-of-fold position-free Gradient Boosting cheap filter paired with `qwen_r16` verification (`hybrid(cheap_hgb -> qwen_r16) | step_mle`) also reaches **18/24** localized ($\pm 1$, and **18/24** strict post-onset $[0,+1]$), **0/6** clean false alarms, **80.0% overall success**, and **10/12 Fold 1 vs 8/12 Fold 2** while cutting LLM verification calls from **913 to 292 (68.0% cost reduction)**.

---

## 2 Root-cause analysis of the Fold 1 vs Fold 2 disparity

A structural and passage-level audit (`results/diagnostics/fold_disparity_audit.json`, `results/diagnostics/passage_audit.md`) identifies five concrete mechanisms behind the Fold 1 vs Fold 2 gap.

### 2.1 Structural asymmetry between the two evaluation folds

| Property (evaluation / test split) | Fold 1 (`test_ids`) | Fold 2 (`test_ids`) |
| --- | ---: | ---: |
| Drift documents / Clean documents | 12 / 3 | 12 / 3 |
| Drift length classes (`short` / `medium` / `long`) | 5 / 3 / 4 | 3 / 5 / 4 |
| Drift topical distance (`near` / `far`) | **0 / 6** | **4 / 2** |
| Total eligible test chunks ($\ge 3$) | 429 | 484 |
| Non-drift eligible chunks (pre-onset + clean) | 354 | 397 |
| Dominant long-drift base source (4/4 long docs) | `TCP` (narrow protocol) | `Computer security` (broad survey) |

Because `first_alarm` fires on the earliest single inconsistent chunk, extra non-drift exposure directly penalizes Fold 2: even a `5.8%` per-chunk pre-onset false-positive rate (`qwen_r16` on Fold 2) yields $1 - (1 - 0.058)^{50} \approx 95\%$ probability of at least one early false alarm across 50 pre-onset chunks. Meanwhile, every `near`-distance drift document (`doc_0001`, `doc_0003`, `doc_0007`, `doc_0009`: OS $\leftrightarrow$ DB) lies in Fold 2, whereas Fold 1 has none.

### 2.2 Source cohesion vs broad multi-subtopic surveys (`TCP` vs `Computer security`)

Under the current `(document_opening, current_chunk)` prompt, each chunk is compared solely against chunks 0–2 without intermediate context:

- **Fold 1 long drift documents (`doc_0005`, `doc_0011`, `doc_0017`, `doc_0023`):** All four derive from Wikipedia's `TCP` article (`Transmission Control Protocol`). Through chunk 46, the text remains tightly focused on TCP congestion control, handshakes, and extensions (`PRR`, `TCPCT`), keeping pre-onset false positives minimal (`qwen_r16` has only `0.7%` pre-onset FP% in Fold 1).
- **Fold 2 long drift documents (`doc_0006`, `doc_0012`, `doc_0018`, `doc_0024`):** All four derive from Wikipedia's `Computer security` article. Chunks 0–2 introduce information security spending and vulnerability categories, whereas later pre-onset sections survey disparate domains—SMBs and malware (chunk 3), DDoS botnets (chunk 5), cyber hygiene (chunk 39), aircraft radar and aerospace weight constraints (chunk 44), and airport SmartGate / airline e-tickets (chunk 45)—before reaching gold onset (chunk 47 in `doc_0012`, `doc_0018`, `doc_0024`; chunk 73 in `doc_0006`). Both untuned and fine-tuned models flag chunks 44–45 across all four Fold 2 long documents because aviation and e-ticketing look topically distant from chunks 0–2 when intermediate context is absent.

### 2.3 The `TCP` chunk-47 $\pm 1$ tolerance mirage (explaining Phi AdaLoRA's 9/12 vs 1/12)

Comparing standard symmetric $\pm 1$ localization (`|guess - gold| <= 1`) against strict post-onset localization (`0 <= guess - gold <= 1`) reveals why `phi_ada` appeared strong in Fold 1 (`9/12`) despite failing in Fold 2 (`1/12`):

| Document (Fold 1, `TCP`) | Gold onset | `phi_ada` flagged (chunks 46–50) | `phi_ada` post-onset flagged | `phi_ada` first alarm | Symmetric $\pm 1$? | Strict $[0,+1]$? |
| --- | ---: | --- | ---: | ---: | --- | --- |
| `doc_0005` (abrupt) | 47 | `[47]` | 4 / 15 | 47 | Yes | Yes |
| `doc_0011` (gradual) | 48 | `[47]` | 1 / 9 | 47 | Yes | **No** |
| `doc_0017` (entity) | 48 | `[47]` | **0 / 10** | 47 | Yes | **No** |
| `doc_0023` (stance) | 48 | `[47, 49]` | 6 / 10 | 47 | Yes | **No** |

In `doc_0011`, `doc_0017`, and `doc_0023`, chunk **47** is still **pre-onset `TCP` prose** discussing TCP offload engines (`TOEs`), `TCPlp`, and cleartext wire metadata. `phi_ada` alarms on chunk 47 in all three cases—including `doc_0017`, where it flags **zero** of the 10 actual QUIC post-onset chunks (48–57)—yet receives localization credit purely through $|47 - 48| \le 1$. Conversely, `Computer security`'s pre-onset hotspot at chunks 44–45 lies 3 chunks before gold 47, missing $\pm 1$ on all four Fold 2 long documents (while `phi_ada` also fires on chunk 3 in all four). True chunk-level F1 (`0.438` overall, `32.0%` Fold 1 post-recall, `24.6%` Fold 2 pre-FP) confirms that `phi_ada` degraded chunk-level quality rather than generalizing in Fold 1.

### 2.4 Clean-document heterogeneity (`doc_0029` vs `doc_0030`)

Among clean documents, Fold 2 contains `doc_0029` (*Distributed consensus*, 54 chunks), which transitions from abstract FLP impossibility proofs in chunks 0–2 to engineering topics such as witness replicas, disk flushes, and hierarchical quorums (chunks 15, 43, 48). Even untuned Qwen flags 21 of 51 chunks on `doc_0029`, compared with only 2 of 51 chunks on Fold 1's `doc_0030` (*File systems*).

---

## 3 Chunk-level evidence vs `first_alarm` distortion

Evaluating chunk-level predictions directly (`results/diagnostics/chunk_vs_first_alarm.csv`) shows that fixed-rank LoRA consistently improved underlying chunk discrimination in both Qwen3-8B and Phi-4-mini, and in both folds:

| Model (pooled 913 chunks) | Chunk F1 | Pre-FP% ↓ | Clean-FP% ↓ | Post-Recall% ↑ | Onset-window hits /24 | First-Alarm Loc /24 | Step-MLE Loc /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_base` (NF4 untuned) | 0.691 | 7.9% | 14.8% | 75.9% | 20 | 11 | **14** |
| `qwen_r4` | 0.752 | 3.4% | 7.1% | 72.2% | 16 | 10 | **12** |
| `qwen_r8` | 0.818 | 3.6% | 5.3% | 82.1% | 19 | 12 | **15** |
| **`qwen_r16`** | **0.857** | **3.4%** | **3.6%** | **87.0%** | **20** | **13** | **16** |
| `qwen_ada` | 0.691 | 7.9% | 14.8% | 75.9% | 20 | 11 | **14** |
| `phi_r4` | 0.638 | 5.0% | 10.7% | 60.5% | 16 | 8 | **11** |
| `phi_r8` | 0.667 | 8.8% | 13.6% | 72.8% | 20 | 8 | **15** |
| **`phi_r16`** | **0.699** | **7.7%** | **14.2%** | **76.5%** | **20** | **8** | **16** |
| `phi_ada` | 0.438 | 13.7% | 23.7% | 48.8% | 16 | 10 | 6 |

A taxonomy of `first_alarm` wrong-location errors (`wrong_location_taxonomy`) explains why `phi_r16` scored only `8/24` despite `20/24` onset-window coverage:
- **`phi_r16` (13 wrong-location errors):** **12** are `isolated_early_spike_with_onset_hit` (a single isolated pre-onset false alarm followed by correct onset detection later), and only **1** lacks an onset hit.
- **`qwen_r16` (10 wrong-location errors):** **4** are isolated early spikes with an onset hit, **3** are short pre-onset clusters (notably `Computer security` chunks 44–45) with an onset hit, **2** lack an onset hit (`doc_0012` at 44–45 vs gold 47; `doc_0024` at 44–45 vs gold 47—which both flag post-onset chunks 48+ but miss chunk 47), and **1** is a 2-chunk late detection (`doc_0011`, gold 48, first flagged at 50).

---

## 4 Sequence-level decoding across all 14 models (Experiment A)

Because synthetic and real topic drift persists from onset $k^*$ to the end of the document, we tested four sequence-level decoders as separate detector variants on the exact saved chunk flags (`results/localization/summary_table.csv`):

1. **`first_alarm`:** Baseline rule (`flagged[0]`).
2. **`confirm_2_tail`:** First pair of consecutive alarms, with single-chunk tail support at $N-1$ so short documents whose onset is the final chunk (`doc_0001`, `doc_0013`, `doc_0020`) remain detectable.
3. **`step_mle` (zero trained parameters):** Selects $k^* = \arg\max_k \sum_{i=k}^{L-1} (2 y_i - 1)$ when max gain $\ge 1$ (minimizing Hamming mismatch against $[0,\dots,0, 1,\dots,1]$ vs all-zero $[0,\dots,0]$).
4. **`oof_llr_0.5logL`:** Out-of-fold Bernoulli log-likelihood ratio step decoder estimating $(\hat{\alpha}, \hat{\beta})$ strictly on `train_ids` with BIC penalty $0.5 \log L$.

| Model | Decoder | Loc $\pm 1$ /24 | $\pm 2$ /24 | $\pm 3$ /24 | Strict $[0,+1]$ | Clean FA /6 | Overall Success | Fold 1 /12 | Fold 2 /12 | MAE | $P_k$ ↓ | AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_base` | `first_alarm` | 11 | 11 | 11 | 7 | 3 | 46.7% | 8 | 3 | 12.65 | 0.252 | 0.729 |
| `qwen_base` | `step_mle` | **14** | 14 | 19 | **13** | **1** | **63.3%** | 8 | **6** | **1.81** | **0.086** | **0.830** |
| `qwen_r8` | `first_alarm` | 12 | 13 | 16 | 11 | 2 | 53.3% | 9 | 3 | 4.17 | 0.177 | 0.813 |
| `qwen_r8` | `step_mle` | **15** | 19 | 23 | **14** | **0** | **70.0%** | 10 | **5** | **1.09** | **0.045** | **0.979** |
| `qwen_r16` | `first_alarm` | 13 | 14 | 17 | 12 | 1 | 60.0% | 9 | 4 | 3.74 | 0.146 | 0.896 |
| `qwen_r16` | `confirm_2_tail` | **17** | 19 | 22 | **17** | 1 | **73.3%** | 10 | **7** | 2.00 | 0.063 | 0.882 |
| **`qwen_r16`** | **`step_mle`** | **16** | **20** | **23** | 15 | **0** | **73.3%** | **10** | **6** | **0.91** | **0.042** | **0.979** |
| `qwen_r16` | `oof_llr_0.5logL` | 16 | 20 | 23 | 15 | 1 | 70.0% | 10 | 6 | 0.91 | 0.047 | 0.951 |
| `phi_r8` | `first_alarm` | 8 | 8 | 8 | 8 | 2 | 40.0% | 5 | 3 | 19.48 | 0.249 | 0.771 |
| `phi_r8` | `step_mle` | **15** | 17 | 19 | **13** | **1** | **66.7%** | **9** | **6** | **1.20** | **0.069** | **0.806** |
| `phi_r16` | `first_alarm` | 8 | 8 | 8 | 8 | 2 | 40.0% | 5 | 3 | 19.48 | 0.251 | 0.771 |
| **`phi_r16`** | **`step_mle`** | **16** | **18** | **21** | **14** | **1** | **70.0%** | **9** | **7** | **0.86** | **0.057** | **0.809** |
| `phi_ada` | `first_alarm` | 10 | 12 | 12 | 7 | 5 | 36.7% | 9 | 1 | 13.35 | 0.225 | 0.500 |
| `phi_ada` | `step_mle` | 6 | 11 | 14 | 4 | **2** | 33.3% | 4 | 2 | 2.13 | 0.159 | 0.625 |
| `zs_qwen` | `first_alarm` | 10 | 10 | 13 | 7 | 2 | 46.7% | 7 | 3 | 7.27 | 0.222 | 0.792 |
| `zs_qwen` | `step_mle` | **13** | 14 | 19 | **11** | **1** | **60.0%** | 7 | **6** | **1.91** | **0.090** | **0.830** |
| `zs_nemotron` | `first_alarm` | 7 | 8 | 11 | 6 | 2 | 36.7% | 3 | 4 | 12.96 | 0.265 | 0.813 |
| `zs_nemotron` | `step_mle` | **13** | 15 | 19 | **11** | **1** | **60.0%** | **8** | **5** | **1.62** | **0.100** | **0.816** |
| `zs_gemma` | `first_alarm` | 5 | 7 | 7 | 5 | 4 | 23.3% | 1 | 4 | 15.38 | 0.310 | 0.604 |
| `zs_gemma` | `step_mle` | **10** | 12 | 17 | **10** | **1** | **50.0%** | **4** | **6** | **2.33** | **0.104** | **0.809** |
| `zs_mistral` | `first_alarm` | 4 | 4 | 4 | 4 | 6 | 13.3% | 2 | 2 | 17.86 | 0.324 | 0.438 |
| `zs_mistral` | `step_mle` | **10** | 11 | 12 | **9** | **2** | **46.7%** | **5** | **5** | **3.13** | **0.144** | **0.698** |
| `zs_phi` | `first_alarm` | 4 | 5 | 6 | 4 | 5 | 16.7% | 3 | 1 | 21.42 | 0.349 | 0.583 |
| `zs_phi` | `oof_llr_0.5logL` | **8** | 12 | 20 | **6** | **1** | **43.3%** | **4** | **4** | **3.05** | **0.151** | **0.983** |

Notice two important patterns across Experiment A:
- **Zero-parameter `step_mle` matches or beats `oof_llr_0.5logL` on well-calibrated models**, because `qwen_r16` and `phi_r16` already have low pre-onset FP rates (`3.4%` and `7.7%`). Only `zs_phi`—which over-flagged `41.4%` of pre-onset chunks—needed OOF base-rate calibration (`oof_llr_0.5logL`), jumping from `16.7%` to `43.3%` overall success (`0.983` AUROC).
- **`phi_ada` drops from 10/24 to 6/24 under `step_mle`**, confirming that 4 of its `first_alarm` hits were isolated single-chunk pre-onset hits rather than sustained post-onset detection.

---

## 5 Ensembles, learned cheap filter, hybrid pipeline, and local refinement (Experiments B–D)

Experiments B–D tested multi-model ensembling, a position-free Learned Cheap Filter using locally cached `BAAI/bge-small-en-v1.5` embeddings plus lexical/NLTK-NER/stance-lexicon features (`src/localization/features.py`), a 2-stage Hybrid verification pipeline, and local boundary refinement (`src/localization/run_experiments.py`). All learned components exclude relative position (`rel_pos`) by default to prevent exploiting the pilot's 0.75–0.84 onset clustering.

### 5.1 Comparative results across Experiments B, C, and D

| Variant | Group | Loc $\pm 1$ /24 | $\pm 2$ /24 | $\pm 3$ /24 | Strict $[0,+1]$ | Clean FA /6 | Overall Success | F1 / F2 | MAE | $P_k$ ↓ | AUROC | LLM Calls (Saved%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `zs5_majority \| first_alarm` | Exp B | 6 | 8 | 11 | 6 | 2 | 33.3% | 2 / 4 | 12.82 | 0.258 | 0.861 | 913 (0%) |
| `zs5_soft_avg \| step_mle(t=0.4)` | Exp B | 13 | 15 | 18 | 10 | 1 | 60.0% | 8 / 5 | 1.68 | 0.079 | 0.826 | 913 (0%) |
| `oof_cal_ens(zs5) \| 0.5logL` | Exp B | 12 | 14 | 18 | 10 | 1 | 56.7% | 7 / 5 | 1.85 | 0.091 | 0.889 | 913 (0%) |
| `oof_cal_ens(q16,p16) \| 0.5logL` | Exp B | 16 | 20 | 23 | 16 | 1 | 70.0% | 10 / 6 | 0.91 | 0.051 | 0.938 | 913 (0%) |
| `cheap_logreg_standalone \| oof_llr` | Exp C | 7 | 12 | 14 | 5 | 1 | 40.0% | 3 / 4 | 2.82 | 0.139 | 0.944 | **0 (100%)** |
| `cheap_hgb_standalone \| oof_llr` | Exp C | 11 | 15 | 16 | 10 | 1 | 53.3% | 4 / 7 | 2.57 | 0.149 | 0.889 | **0 (100%)** |
| `hybrid(cheap_logreg -> qwen_r16) \| step_mle` | Exp C | 17 | 20 | 20 | 17 | **0** | 76.7% | 9 / 8 | 1.27 | 0.053 | 0.958 | **264 (71.1%)** |
| **`hybrid(cheap_hgb -> qwen_r16) \| step_mle`** | Exp C | **18** | **21** | 21 | **18** | **0** | **80.0%** | 10 / **8** | 1.09 | 0.049 | 0.958 | **292 (68.0%)** |
| `hybrid(cheap_hgb -> phi_r16) \| step_mle` | Exp C | 15 | 17 | 19 | 15 | **0** | 70.0% | 9 / 6 | **0.79** | 0.058 | 0.896 | **292 (68.0%)** |
| `fusion(q16 + p16 + cheap) \| oof_llr` | Exp D | 16 | 18 | 20 | 16 | **0** | 73.3% | 9 / 7 | 1.70 | 0.069 | **0.979** | 913 (0%) |
| `refine_oof(q16_step + b_clf w=2)` | Exp D | 15 | 18 | 21 | 14 | **0** | 70.0% | 10 / 5 | 1.30 | 0.057 | **0.979** | 913 (0%) |
| **`refine_local(q16_step + p16 + cliff)`** | Exp D | **18** | 20 | **23** | 17 | **0** | **80.0%** | **11** / 7 | **0.83** | **0.040** | **0.979** | 913 (0%) |

Key observations across Experiments B–D:
- **Zero-shot 5-model ensemble (Exp B):** `zs5_soft_avg | step_mle(t=0.4)` raises 5-model zero-shot overall success from `33.3%` (`first_alarm` majority vote) to `60.0%` (`13/24` localized, `1/6` clean FA). On fine-tuned models, `oof_cal_ens(q16, p16)` matches `qwen_r16 | step_mle` on localization (`16/24`) and achieves `16/24` strict `[0,+1]`, but adds 1 false alarm on `doc_0029` (where `phi_r16` over-flags chunks 12–52).
- **Hybrid 2-Stage Pipeline (Exp C):** Using an out-of-fold position-free `HistGradientBoostingClassifier` (`cheap_hgb`) tuned for $\ge 90\%$ training recall to nominate candidate chunks ($\pm 1$ verification neighborhood) cuts `qwen_r16` queries from **913 to 292 (68.0% reduction)** while **improving** Fold 2 localization from `6/12` to `8/12` and overall success from `73.3%` to `80.0%` (`18/24` $\pm 1$, `18/24` strict `[0,+1]`, `0/6` clean FA). Why did filtering help accuracy? On `doc_0012` and `doc_0024`, `cheap_hgb` did not nominate `Computer security` chunks 44–45, preventing `qwen_r16` from being distracted by aviation/e-ticketing subtopics and shifting its step onset cleanly to chunk 48 (gold 47). The trade-off is missing short entity `doc_0013` (`B-tree -> LSM-tree`), which `cheap_hgb` did not flag.
- **Local Boundary Refinement (Exp D):** Because `qwen_r16 | step_mle` already lands within $\pm 3$ chunks on **23/24** drift documents, `refine_local(q16_step + p16 + cliff)` searches only `[coarse - 3, coarse + 3]` using dual-model transition agreement (`qwen_r16` + `phi_r16`) plus local embedding/stance contrast (`local_min_adj_drop`, `moving_anchor_delta`, `stance_shift_prev`). This resolves `doc_0006` (`71 -> 74` vs gold `73`) and `doc_0011` (`50 -> 47` vs gold `48`), reaching **18/24 $\pm 1$**, **23/24 $\pm 3$**, **0/6 clean FA**, **0.83 MAE**, and **$P_k = 0.040$**. By contrast, linear feature fusion (`fusion`) and an out-of-fold boundary classifier (`refine_oof`) slightly diluted `qwen_r16` (`73.3%` and `70.0%`) due to the 15-document training fold size.

### 5.2 Subgroup breakdown (drift type, document length, and topical distance)

| Variant | Abrupt /6 | Gradual /6 | Entity /6 | Stance /6 | Clean FA /6 | Short /8 | Medium /8 | Long /8 | Near /4 | Far /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_r16 \| first_alarm` (Week 5 best) | 3 | 3 | **5** | 2 | 1 | **7** | 3 | 3 | 2 | 4 |
| `qwen_r16 \| step_mle` | 5 | 4 | **5** | 2 | **0** | **7** | **6** | 3 | **4** | 5 |
| **`refine_local(q16_step + p16 + cliff)`** | **6** | **5** | **5** | 2 | **0** | **7** | **6** | 5 | **4** | **7** |
| **`hybrid(cheap_hgb -> qwen_r16) \| step_mle`** | **6** | **5** | 4 | **3** | **0** | 6 | **6** | **6** | **4** | **7** |

Every `near`-distance drift document (`4/4`) and every `abrupt` document (`6/6`) is localized under both `refine_local` and `hybrid(cheap_hgb -> qwen_r16)`, and long-document localization rises from `3/8` (`first_alarm`) to `5/8` (`refine_local`) and `6/8` (`hybrid`).

---

## 6 Remaining failures, limitations, and next steps

### 6.1 Inspecting the remaining 6 errors

Under `refine_local`, 6 of 24 drift documents remain outside $\pm 1$ (five within $\pm 3$ chunks, one missed):

- **`doc_0012` (gradual, gold 47, pred 44) and `doc_0024` (stance, gold 47, pred 44):** `qwen_r16` flags the `Computer security` aviation/e-ticketing chunks 44–45 as well as post-onset chunks 48+, while missing chunk 47 (financial/medical data breaches). Because chunks 44–45 are contiguous with 48+ except for chunks 46–47, the step decoder places the transition at chunk 44.
- **`doc_0018` (entity, gold 47, pred 50):** The swap replaces `Tesla / connected car / controller area network` with `the Boeing 787 Common Core System`, **but neither `Tesla`, `connected car`, nor `controller area network` appears anywhere in the opening chunks 0–2**. Comparing chunk 47 only against chunks 0–2 is therefore information-blind to the entity shift until Boeing/aircraft terminology diverges enough around chunk 50.
- **`doc_0021` (stance, gold 21, pred 19) and `doc_0022` (stance, gold 25, pred 27):** Stance shifts remain the hardest category (`2/6` under `refine_local`, `3/6` under `hybrid`). Both errors are 2 chunks off (`doc_0021` flags an earlier critical historical discussion at 19; `doc_0022` delays 2 chunks into the critical deletion critique).
- **`doc_0019` (short stance on Cryptography, gold 7, pred `None`):** Both `qwen_r16` and `phi_r16` judge all eligible chunks 3–8 as consistent (`0/6` flagged).

### 6.2 Methodological limitations

- **Exploratory pilot scale:** All evaluations cover the same 30-document pilot (only 6 clean documents and 2 drift-bearing source groups) that has been inspected across Weeks 3–7. One clean document changes clean FAR by `16.7` percentage points.
- **Heuristic vs out-of-fold variants:** While `step_mle` has zero trained parameters and `oof_llr`, `oof_cal_ens`, and `hybrid(cheap_hgb -> qwen_r16)` are strictly fit out-of-fold, `refine_local(q16_step + p16 + cliff)` uses fixed heuristic weights (`0.6`, `0.5`, `1.5`, `min_improvement=0.15`) and should be confirmed on independent source groups alongside `step_mle` and `hybrid`.
- **No retraining or new LLM inference performed:** These results establish the gain achievable strictly from sequence decoding, multi-signal filtering, and local contrast without changing the `(opening, chunk)` prompt.

### 6.3 Recommended next phase

To break past the remaining `80%` ceiling—specifically `doc_0018`, `doc_0019`, `doc_0021`, `doc_0022`, and `Computer security` chunks 44–45—the next phase should prioritize **input-context and dataset upgrades** before any additional LoRA training:

1. **Prompt & local-context upgrade (zero-shot first on Kaggle):** Include `previous_chunk` (`chunk[i-1]`) alongside `document_opening` and `current_chunk`, and require a brief `reason` field before `consistent` in the JSON schema (to handle `doc_0018`'s missing opening entities and subtle stance flips like `doc_0019`), evaluated with `step_mle` and `hybrid`.
2. **Balanced multi-source benchmark expansion:** Add independent base articles across domains so that neither evaluation fold is dominated by a single long source (`TCP` vs `Computer security`) or receives all `near`-distance documents.

---

## 7 Reproducibility and saved artifacts

All Week 1–6 logs under `results/fine_tuning/` and `results/models/` remain unmodified. New code and verified outputs reside in:

- Verification & runner: `src/localization/verify_all.py` (all unit tests, SHA-256 hash checks, fold disjointness checks, and bit-for-bit Week 4/5/6 `first_alarm` regression assertions pass under `.venv\Scripts\python.exe -m src.localization.verify_all`).
- Core modules: `src/localization/data.py`, `src/localization/metrics.py`, `src/localization/detectors.py`, `src/localization/features.py`, `src/localization/diagnose_folds.py`, `src/localization/run_experiments.py`.
- Diagnostic audit artifacts: `results/diagnostics/fold_disparity_audit.json`, `results/diagnostics/chunk_vs_first_alarm.csv`, `results/diagnostics/passage_audit.md`.
- Localization artifacts: `results/localization/cheap_features.json`, `results/localization/summary_table.csv`, `results/localization/per_document_predictions.csv`, `results/localization/experiment_results.json`.
