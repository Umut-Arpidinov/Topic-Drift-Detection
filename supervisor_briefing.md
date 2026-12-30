# Fine-tuning for drift detection: experimental summary

Updated 20 November 2026

## Main finding

The experiment evaluated whether fine-tuning improves localization of the point where a document becomes inconsistent with its opening. **Qwen3-8B with LoRA rank 16 gave the best observed results:** it localized 13 of 24 drift onsets and falsely flagged one of six clean documents. The untuned baseline localized 11 onsets and falsely flagged three clean documents. AdaLoRA did not improve detection in this experiment.

## 1. Experimental approach and rationale

| Step | Implementation | Rationale |
| --- | --- | --- |
| Preserve the benchmark | Used the same 30 documents, chunking, prompts, and first-alarm rule | Make the before/after comparison about training rather than a changed detector |
| Separate training and evaluation | Used two source-grouped folds, each with 15 training and 15 evaluation documents | Reduce leakage from related source material |
| Train a small supervised baseline | Fully fine-tuned ModernBERT for three epochs | Test whether a smaller classifier can learn the task |
| Establish a matched Qwen baseline | Evaluated untuned Qwen using the same NF4 quantization and decoding as the trained models | Avoid confusing backend or quantization changes with training gains |
| Compare fixed-rank adaptation | Trained fresh LoRA adapters at ranks 4, 8, and 16 in both folds | Test different amounts of adaptation capacity |
| Test adaptive allocation | Trained AdaLoRA in both folds, starting at rank 12 and targeting average rank 8 | Test whether distributing capacity unevenly across modules helps |

**Full fine-tuning** updates all model weights. **LoRA** freezes the base model and trains small added matrices, collectively called an **adapter**. **Rank** controls the size of those matrices; it is a capacity setting, not a quality score. **AdaLoRA** adjusts the rank allocation across modules during training.

Qwen's base weights were stored in 4-bit NF4 format to fit GPU memory. LoRA and AdaLoRA adapted the attention query (Q) and value (V) projections: two modules in each of 36 layers. All runs used three epochs and a fresh adapter for each fold. Final-epoch selection was fixed before evaluation.

## 2. Dataset and evaluation protocol

The pilot contains six documents each with abrupt, gradual, entity, and stance drift, plus six clean documents. There are ten short, ten medium, and ten long documents.

Each document is divided into complete 150-word chunks. The first three chunks form the reference opening. The model compares each later chunk independently against that opening. **The first inconsistent chunk becomes the predicted onset.** Confidence is generated but is not calibrated or used to trigger alarms.

| Fold | Training documents / chunks | Evaluation documents / chunks |
| --- | ---: | ---: |
| Fold 1 | 15 / 484 | 15 / 429 |
| Fold 2 | 15 / 429 | 15 / 484 |

Fold 2 reverses the assignments. Pooling both folds gives one held-out prediction per document and 913 chunk judgments. These are two independently trained adapters, not one model trained on all 30 documents. The split audit found no shared source titles or identical complete chunks between training and evaluation sides.

Training targets were derived from the annotated onset: clean and pre-onset chunks receive `none`; chunks at or after onset receive the mapped drift category. Abrupt and gradual map to `topic`. These are **weak labels**, not independent annotations of every chunk. Approximately 82% of training targets are `none`.

## 3. Comparative results

- **Localized:** predicted onset is within one chunk of the gold onset.
- **Clean false alarm:** a clean document is incorrectly flagged; lower is better.
- **Document F1:** measures whether drift documents receive an alarm anywhere, even at the wrong location.
- **Overall success:** correctly localized drift documents plus correctly accepted clean documents, divided by 30.

| Method | Localized /24 | Clean false alarms /6 | Document F1 | Overall success |
| --- | ---: | ---: | ---: | ---: |
| ModernBERT, full fine-tuning* | 0 | 0 | 0.0% | 20.0% |
| Untuned Qwen NF4 | 11 | 3 | 92.0% | 46.7% |
| Qwen LoRA rank 4 | 10 | 2 | 91.7% | 46.7% |
| Qwen LoRA rank 8 | 12 | 2 | 93.9% | 53.3% |
| **Qwen LoRA rank 16** | **13** | **1** | **95.8%** | **60.0%** |
| Qwen AdaLoRA, target average rank 8 | 11 | 3 | 92.0% | 46.7% |

*Encoder results come from the recorded notebook outputs; its artifacts are not in the uploaded fine-tuning directory. Qwen results are supported by the saved project evaluations.*

**The encoder predicted `none` for every chunk.** Its 20% success comes entirely from accepting the six clean documents. Class imbalance is a plausible contributor, but the cause has not been isolated. This result does not establish that encoders cannot solve the task.

**Rank 4 traded fewer false alarms for worse localization.** Rank 8 produced a small improvement. **Rank 16 improved overall success from 14/30 to 18/30 documents:** two additional localized onsets and two additional clean acceptances.

**High F1 does not mean accurate localization.** Rank 16 still has ten wrong-location alarms and one missed drift document. Its 95.8% document F1 accompanies only 54.2% onset localization.

## 4. Results by fold, drift type, and document length

| Breakdown | Untuned localized | Rank 16 localized |
| --- | ---: | ---: |
| Fold 1 | 8/12 | 9/12 |
| Fold 2 | 3/12 | 4/12 |
| Entity drift | 3/6 | 5/6 |
| Short documents | 7/8 | 7/8 |
| Medium documents | 0/8 | 3/8 |
| Long documents | 4/8 | 3/8 |

Rank 16 improves both folds, but Fold 2 remains much harder. Its net localization gain by drift type is concentrated in entity drift; abrupt, gradual, and stance localization counts match the baseline. It improves medium documents while losing one long-document localization, so the benefit is not uniform.

For example, `doc_0015` has gold onset 28. The baseline and ranks 4 and 8 predict chunk 20; rank 16 predicts 28. This improves localization without changing document-level detection, because both predictions already count as alarms on a drift document.

## 5. AdaLoRA results and rank allocation

AdaLoRA reduced its allocation from 864 to 576 rank components across 72 modules. Final module ranks ranged from 4–12 in Fold 1 and 4–11 in Fold 2. The average rank was 8 in each fold, so adaptive allocation did occur.

However, comparison of all 913 raw judgments with the baseline found:

| Output | Number changed |
| --- | ---: |
| Chunk consistency decisions | 0/913 |
| Chunk drift-type labels | 0/913 |
| Document first-alarm predictions | 0/30 |
| Generated confidence values | 4/913 |

The four confidence changes do not affect the detector. **This AdaLoRA configuration produced no detection improvement.** It does not prove that its weights or logits were unchanged. The reason for the unchanged decisions remains unresolved.

AdaLoRA also differs from fixed rank 8 in initialization, initial capacity, and orthogonality regularization. Its loss includes that regularization term and cannot be directly compared with LoRA loss. A decreasing training loss is not evidence of improved held-out detection.

## 6. Training cost

| Method | Trainable parameters | Both-fold training time | Peak allocated GPU memory |
| --- | ---: | ---: | ---: |
| LoRA rank 4 | 1.92 million | 214.3 min | 12.12 GiB |
| LoRA rank 8 | 3.83 million | 232.1 min | 12.14 GiB |
| LoRA rank 16 | 7.67 million | 224.5 min | 12.20 GiB |
| AdaLoRA, initial allocation | 5.75 million | 212.3 min | 12.26 GiB |

Each run used one Tesla T4. Times exclude checkpoint saving and evaluation. Rank 16 trains approximately 0.0935% of logical model parameters. AdaLoRA's final rank budget is not a parameter count, and masking components does not automatically reduce training memory. These individual timings do not establish a general speed ranking.

## 7. Conclusions, limitations, and remaining work

**Supported conclusion:** rank 16 is the strongest observed Qwen configuration in this pilot under the unchanged detector. AdaLoRA is a valid negative result for the tested settings.

**Limits:** there are only 30 documents, six clean examples, two drift-bearing source groups, and one seed per configuration. Chunk labels are weak and imbalanced. The pilot has been inspected repeatedly and has no independent validation set for choosing the best rank. One clean document changes false-alarm rate by 16.7 percentage points.

**Remaining work:** completion of the comparison plots, Nemotron fine-tuning, and evaluation of selected configurations on new source groups. The completed AdaLoRA result will be retained; changes to its training would constitute separate exploratory experiments.

## Summary

The completed experiments comprise an encoder baseline, three fixed-rank Qwen LoRA configurations, and AdaLoRA under the same source-grouped evaluation and first-alarm detection rule. Rank 16 improved overall success from 46.7% to 60.0%, although onset localization remains difficult. AdaLoRA allocated rank unevenly without changing detection decisions. Confirmation on additional source groups is required before drawing broader conclusions.

Source: `report_week5.md` and saved evaluations under `results/fine_tuning/`.
