# Supervisor Briefing: Fold Disparity & Localization Fix

Updated 18 December 2026

## Bottom line

**Fine-tuning worked strongly at the chunk level; the `first_alarm` decision rule hid it.** Replacing `first_alarm` (`flagged[0]`) with persistent-drift step decoding (`step_mle`)—plus local boundary refinement or a 2-stage hybrid cheap filter—lifts overall success from **60.0% to 80.0% (24/30, 0/6 clean false alarms)** with **zero retraining** and up to **68.0% fewer LLM calls**.

## 1. Why Fold 1 outperformed Fold 2

| Factor | Fold 1 (`test_ids`) | Fold 2 (`test_ids`) | Impact |
| --- | --- | --- | --- |
| Long-doc base source (4/4 docs) | `TCP` (narrow protocol) | `Computer security` (broad survey) | Chunks 44–45 (aviation/e-tickets) trigger pre-onset alarms across all 4 Fold 2 long docs |
| `near`-distance drift docs | 0 / 4 | **4 / 4** (`OS` ↔ `DB`) | Harder subtle shifts concentrated in Fold 2 |
| Non-drift chunk exposure | 354 chunks | **397 chunks** (484 total) | More pre-onset opportunities for an early false alarm under `first_alarm` |
| `TCP` chunk-47 $\pm 1$ artifact | 3 docs at gold `48` flag pre-onset `47` | Hotspot `44–45` misses gold `47` by 3 | `phi_ada` flags chunk `47` and **0/10** post-onset chunks on `doc_0017`, yet passes $\pm 1$ |
| Clean long-doc difficulty | `doc_0030` (2/51 flagged by `qwen_base`) | `doc_0029` (21/51 flagged by `qwen_base`) | Legitimate theory-to-engineering shift triggers clean alarms |

## 2. Chunk-level proof vs `first_alarm` distortion

| Model (pooled 913 chunks) | Chunk F1 | Pre-FP% ↓ | Post-Recall% ↑ | Onset-window hits /24 | First-Alarm Loc /24 | Step-MLE Loc /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_base` (NF4 untuned) | 0.691 | 7.9% | 75.9% | 20 | 11 | **14** |
| **`qwen_r16` (LoRA r16)** | **0.857** | **3.4%** | **87.0%** | **20** | 13 | **16** |
| **`phi_r16` (LoRA r16)** | **0.699** | 7.7% | 76.5% | **20** | 8 | **16** |
| `phi_ada` (AdaLoRA) | 0.438 | 13.7% | 48.8% | 16 | 10 | 6 |

- `phi_r16` had **12/13** wrong-location `first_alarm` errors caused by isolated single-chunk pre-onset spikes on documents where it later detected the true onset.

## 3. Localization results without retraining

All learned components (OOF `cheap_hgb` filter, candidate thresholds, LLR rates) are fit **strictly out-of-fold** (`train_ids` → `test_ids`) and **position-free** (no `rel_pos`).

| Method | Loc $\pm 1$ /24 | $\pm 3$ /24 | Clean FA /6 | Overall Success | Fold 1 /12 | Fold 2 /12 | MAE | $P_k$ ↓ | LLM Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phi_r16 \| first_alarm` (Week 6) | 8 | 8 | 2 | 40.0% | 5 | 3 | 19.48 | 0.251 | 913 |
| `qwen_r16 \| first_alarm` (Week 5 best) | 13 | 17 | 1 | 60.0% | 9 | 4 | 3.74 | 0.146 | 913 |
| `phi_r16 \| step_mle` (0 trained params) | **16** | 21 | 1 | **70.0%** | 9 | **7** | 0.86 | 0.057 | 913 |
| `qwen_r16 \| step_mle` (0 trained params) | **16** | **23** | **0** | **73.3%** | 10 | 6 | 0.91 | 0.042 | 913 |
| **`refine_local(q16_step + p16 + cliff)`** | **18** | **23** | **0** | **80.0%** | **11** | 7 | **0.83** | **0.040** | 913 |
| **`hybrid(cheap_hgb -> qwen_r16) \| step_mle`** | **18** | 21 | **0** | **80.0%** | 10 | **8** | 1.09 | 0.049 | **292 (-68.0%)** |

- **Subgroup gains (`refine_local` / `hybrid` vs `qwen_r16 | first_alarm`):** Abrupt **6/6** (vs 3/6), Gradual **5/6** (vs 3/6), Near **4/4** (vs 2/4), Long **5/8–6/8** (vs 3/8).
- **Why `hybrid` improved Fold 2 (6 → 8/12):** `cheap_hgb` skipped `Computer security` chunks 44–45 in `doc_0012` and `doc_0024`, preventing `qwen_r16` from triggering early (trade-off: missed short entity `doc_0013`).
