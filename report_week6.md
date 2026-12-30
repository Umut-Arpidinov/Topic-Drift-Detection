# Pilot – Week 6 Report

Phi-4-mini fine-tuning: fixed-rank LoRA and AdaLoRA

Updated 4 December 2026

## 1 Goal and completed work

This reporting period extends the fine-tuning study from Qwen3-8B to Microsoft Phi-4-mini-instruct. Fixed-rank LoRA at ranks 4, 8, and 16 and AdaLoRA targeting average rank 8 have completed training and held-out evaluation across both source-grouped folds. Each configuration has 913 held-out chunk judgments covering all 30 documents.

The planned Nemotron experiment encountered GPU-memory failures during adapter compatibility checks on the available Tesla T4 hardware. No completed Nemotron fine-tuning result is reported. Phi was used as the second model for the completed comparison; this does not establish that Nemotron cannot be fine-tuned on other hardware or implementations.

The main finding is a trade-off. Fixed-rank Phi LoRA reduces clean-document false alarms and improves localization over its matched untuned baseline. AdaLoRA achieves the highest Phi localization count, but has more false alarms and a pronounced difference between folds. Increasing fixed rank from 8 to 16 produces no improvement in the aggregate metrics.

## 2 Dataset and unchanged evaluation protocol

The pilot contains 30 documents: six each of abrupt, gradual, entity, stance, and clean documents, with ten each of short, medium, and long documents. Text is divided into complete, non-overlapping 150-word chunks, discarding incomplete trailing chunks. The first three chunks provide a fixed opening reference; each remaining chunk is judged independently against that opening.

| Fold | Train documents | Train chunks | Test documents | Test chunks |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 15 | 484 | 15 | 429 |
| Fold 2 | 15 | 429 | 15 | 484 |

Fold 2 reverses the document assignments. Each run starts from the original base checkpoint with fresh adapters. Source-title and complete-chunk checks reported no overlap between the training and evaluation sides. The split preserves comparability with the Qwen experiments, but each adapter still learns from only 15 documents. Only two source groups contain drift documents, limiting the diversity of the generalization test.

The original prompt and JSON schema are retained. Responses contain consistency, drift type, and confidence. The document prediction is the first inconsistent eligible chunk, indexed from zero. No confidence threshold or smoothing is applied. Localization requires an onset prediction within one chunk of the gold onset. Greedy generation uses JSON token enforcement, a 512-token generation cap, and a 4,096-token context budget without input truncation. Gold labels are excluded from inference prompts.

Document F1 counts any alarm on a drift document as a true positive, even at an incorrect location. Localization rate measures correct onset placement among the 24 drift documents. Clean false-alarm rate measures alarms among the six clean documents. Overall success counts localized drift documents plus correctly accepted clean documents, divided by 30. Combined metrics are calculated from pooled document outcomes rather than averages of fold scores.

## 3 Model, supervision, and implementation

The model is `microsoft/Phi-4-mini-instruct`, pinned to revision `cfbefacb99257ffa30c83adab238a50856ac3083`. The frozen base uses 4-bit NF4 with double quantization and FP16 computation. A new matched NF4 baseline was evaluated; the earlier Qwen baseline and earlier Ollama Phi results are not substitutes for this baseline.

Phi combines query, key, and value projections in a fused layer. A custom wrapper adds separate Q and V adapter updates in all 32 attention layers while leaving the K output unchanged. This gives 64 adapted branches. Compatibility checks verified zero initial updates, unchanged K outputs, finite gradients, and no weight changes before training.

Targets are derived from document onset annotations: clean and pre-onset chunks receive `none`; onset and later chunks receive the document drift category. Abrupt and gradual drift map to `topic`. These are weak chunk labels, not independent human annotations of every passage. Only the JSON prefix containing consistency and drift type is supervised: 13 tokens per example. Prompt tokens are masked, and confidence and end-of-sequence tokens are not training targets.

| Training targets | None | Topic | Entity | Stance |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 397 | 49 | 18 | 20 |
| Fold 2 | 354 | 44 | 18 | 13 |

Approximately 82% of targets are `none`. All runs use three epochs, seed 42, AdamW with learning rate 0.0001 and weight decay 0.01, microbatch size 1, gradient accumulation 8, maximum gradient norm 1.0, linear learning-rate decay, and approximately 10% warmup. There are 183 optimizer updates in Fold 1 and 162 in Fold 2. The final epoch is used for evaluation, without selecting a checkpoint from held-out performance.

Fixed LoRA uses ranks 4, 8, and 16, alpha twice the rank, and dropout 0.05. Trainable parameter counts are 1,310,720; 2,621,440; and 5,242,880 respectively.

AdaLoRA begins at rank 12 per Q/V branch and targets average rank 8, reducing the global budget from 768 to 512. Alpha is 16, dropout is 0.05, beta1 and beta2 are 0.85, and the orthogonality penalty weight is 0.5. The custom Q/V branches use the inspected PEFT formulas and official rank allocator. Allocation is updated after each optimizer step and before gradient clearing, using unscaled, clipped gradients. Final allocation is fixed at update 164 in Fold 1 and 145 in Fold 2. The 64 rank-normalization scalars remain frozen at 12, preserving scaling of 16/(12 + 0.00001).

AdaLoRA has 3,932,928 initially trainable parameters. Checkpoints retain full initial-rank tensors, masks, and frozen rank-normalization scalars; reaching budget 512 does not imply physical tensor compression. Compared with fixed rank 8, AdaLoRA also changes initialization, regularization, and initial capacity. The comparison therefore does not isolate adaptive allocation alone.

## 4 Combined Phi results

| Outcome | Untuned NF4 | LoRA r4 | LoRA r8 | LoRA r16 | AdaLoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Localized drift / 24 | 3 | 8 | 8 | 8 | 10 |
| Wrong location / 24 | 21 | 12 | 13 | 13 | 10 |
| No alarm / 24 | 0 | 4 | 3 | 3 | 4 |
| Clean false alarms / 6 | 6 | 2 | 2 | 2 | 5 |
| Clean correct / 6 | 0 | 4 | 4 | 4 | 1 |

| Metric | Untuned NF4 | LoRA r4 | LoRA r8 | LoRA r16 | AdaLoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Localization | 12.5% | 33.3% | 33.3% | 33.3% | 41.7% |
| Clean false-alarm rate | 100.0% | 33.3% | 33.3% | 33.3% | 83.3% |
| Document F1 | 88.9% | 87.0% | 89.4% | 89.4% | 81.6% |
| Overall success | 10.0% | 40.0% | 40.0% | 40.0% | 36.7% |

Fixed-rank LoRA increases successful document outcomes from 3/30 to 12/30. Rank 8 and rank 16 have identical aggregate metrics and identical document outcome categories. Their first-alarm predictions differ on four documents, including two changes from one-chunk-late to exact localization, without crossing the evaluation tolerance. Doubling trainable parameters from rank 8 to rank 16 therefore gives no measured aggregate benefit in this pilot.

AdaLoRA localizes two additional drift documents relative to fixed LoRA but falsely flags three additional clean documents. Relative to rank 8, it also misses one additional drift document. Its overall success is consequently 11/30 rather than 12/30. The baseline's high F1 despite poor localization results from flagging every document: any alarm on a drift document counts toward detection recall, regardless of onset accuracy.

## 5 Fold differences and error patterns

| AdaLoRA outcome | Fold 1 | Fold 2 |
| --- | ---: | ---: |
| Localized drift | 9/12 | 1/12 |
| Wrong location | 0/12 | 10/12 |
| No alarm | 3/12 | 1/12 |
| Clean false alarms | 2/3 | 3/3 |
| Overall success | 66.7% | 6.7% |

AdaLoRA's localization improvement is concentrated in Fold 1. Fold 2 often alarms well before the annotated onset. Its four long drift documents all trigger at chunk 3, the first eligible chunk, although their gold onsets occur at chunk 47 or 73. These outcomes indicate sensitivity to differences from the opening that are not annotated drift. They do not establish the underlying linguistic cause without a passage-level audit.

| Length class | LoRA r16 localized | AdaLoRA localized | AdaLoRA clean false alarms |
| --- | ---: | ---: | ---: |
| Short | 5/8 | 3/8 | 2/2 |
| Medium | 3/8 | 3/8 | 1/2 |
| Long | 0/8 | 4/8 | 2/2 |

All four long-document AdaLoRA localizations occur in Fold 1; none occurs in Fold 2. All four AdaLoRA misses occur in short documents. By drift type, AdaLoRA localizes 4/6 abrupt cases and 2/6 each of gradual, entity, and stance cases. These small subgroups describe observed behavior rather than stable estimates of category-specific performance.

### How to interpret Fold 1 success

Fold 1's 9/12 localization result is valid under the stated scoring rule, but it does not demonstrate reliable performance across new sources. The manifest shows that all four successful long drift documents in Fold 1 (doc_0005, doc_0011, doc_0017, and doc_0023) use TCP as their base source. All four predictions occur at chunk 47, with gold onsets at chunk 47 or 48. In contrast, the four long drift documents in Fold 2 use Computer security as their base source and all trigger at chunk 3. Thus, the four successful long cases are correlated source-based examples, not four independent demonstrations of generalization to long documents.

A possible explanation is that shared source content or construction makes one set of transitions easier for the opening-comparison detector than the other. The repeated alarm position could reflect a shared textual transition; it does not prove that the model learned the intended distinction between topic, entity, and stance drift. Passage-level comparison is required to establish the cause. The evidence does not establish train-test leakage: related sources were kept on the same side of each split. The concern is limited source diversity and potentially source-specific success within the evaluation set.

Fold 1 also misses three drift documents and falsely flags two of its three clean documents. Its 75.0% drift-localization rate should therefore be reported alongside its 66.7% clean false-alarm rate and the much weaker Fold 2 result. Since both training and evaluation sources change when folds are reversed, the fold difference cannot be attributed solely to easier test documents or solely to better training examples. Additional independent source groups and repeated training seeds would be needed to separate these effects.

### Why early alarms undermine localization

The detector uses the first inconsistent eligible chunk as its final onset prediction. For example, an alarm at chunk 3 is scored as a wrong location when the annotated onset is chunk 47, even if later judgments correctly flag the actual drift. Whether later correct judgments occur in each failed document remains to be checked in the saved logs. A wrong-location outcome alone does not distinguish failure to recognize the true drift from an otherwise useful prediction sequence spoiled by an earlier false alarm.

Long documents provide more pre-onset opportunities for an erroneous alarm. This can reduce document-level localization even when individual chunk judgments are often correct. However, the observed Fold 2 long-document failures already occur at the first eligible chunk, so accumulation of errors over many chunks cannot by itself explain those cases. A mismatch between the opening and legitimate subsequent content, source-specific wording, or annotation ambiguity are possible explanations requiring inspection.

Each request contains the fixed opening and one current chunk, rather than the whole document. These failures therefore do not directly demonstrate a long-context-window limitation. The missing intermediate context may make ordinary topic development appear inconsistent with the opening. The next diagnostic should inspect the first false alarm and its neighboring passages, determine whether false alarms are isolated or sustained, and check predictions around the gold onset. Alarm confirmation or transition scoring could then be tested as separate detector variants, with a no-drift option and independent validation. Choosing the highest generated chunk confidence alone would not establish onset accuracy: a later drifted passage can be more confidently inconsistent than the actual transition. No such decision-rule changes are included in the reported scores.

Both AdaLoRA runs reach the exact target budget. Fold 1 allocates rank zero to six branches and Fold 2 to four branches; the remaining ranks range up to 12. A zero-rank branch disables its adapter update, not the original Q or V projection. Selective allocation is verified, but allocation patterns alone do not demonstrate better generalization.

## 6 Runtime and reproducibility

| Configuration | Trainable parameters at start | Fold 1 minutes | Fold 2 minutes | Peak allocated GPU GiB |
| --- | ---: | ---: | ---: | ---: |
| LoRA r4 | 1,310,720 | 65.2 | 58.3 | 8.34 |
| LoRA r8 | 2,621,440 | 67.8 | 60.6 | 10.34 |
| LoRA r16 | 5,242,880 | 66.6 | 59.3 | 8.40 |
| AdaLoRA | 3,932,928 | 64.8 | 58.2 | 8.44 |

Times exclude checkpoint saving and describe the uploaded completed runs, not total project compute including interrupted runs. Peak memory is the maximum reported across the two folds. Runs occurred in separate notebook sessions; timing and memory differences are descriptive, not a controlled hardware-efficiency comparison. In particular, the larger reported rank-8 memory peak should not be interpreted as a general rank-versus-memory relationship.

Experiments used Kaggle Tesla T4 GPUs with PyTorch 2.11.0+cu130, Transformers 4.57.6, PEFT 0.21.2, bitsandbytes 0.50.2, and lm-format-enforcer 0.11.3. Document hashes, raw-byte manifest hashes, tokenizer-template hashes, rendered prompts, and serialized training-data hashes were checked against the saved reference. Adapter tensors and AdaLoRA scaling denominators were verified before evaluation. Evaluation logs save each request and support resumption. Checkpoints include optimizer, scheduler, gradient scaler, random-number states, and AdaLoRA allocator state where applicable.

## 7 Interpretation and next steps

The completed Phi experiments extend Phases 6 and 7 of the fine-tuning plan. Fixed-rank LoRA offers the better observed balance of localization and false-alarm control. Rank 8 achieves the same aggregate results as rank 16 with half the trainable parameters. AdaLoRA improves localization further but is inconsistent across the two source groups and retains a high clean false-alarm rate.

The prior Qwen rank-16 result remains stronger in absolute observed performance: 13/24 localized drift documents, 1/6 clean false alarms, and 60.0% overall success. Phi rank 16 achieves 8/24, 2/6, and 40.0% respectively. This is a comparison of the tested configurations on the same pilot, not evidence that model size or a particular architecture caused the difference.

The pilot is small, repeatedly inspected, and uses one training seed. Source-grouped held-out evaluation reduces direct source overlap, but does not make the dataset an untouched final test set. Weak onset-derived targets and class imbalance are additional limitations. Training loss reductions cannot substitute for held-out detection performance, and AdaLoRA's total loss includes a regularization term absent from fixed LoRA.

The next analysis should inspect early alarms and clean false positives alongside their source passages, consolidate the Qwen and Phi comparisons, and distinguish detection from localization in the final report. Any further changes motivated by these errors should be evaluated on additional independent source groups. No new threshold, checkpoint selection, or detector rule was introduced for the results reported here.

## 8 Result artifacts

- Phi fixed LoRA: `results/fine_tuning/phi4/rank_4/`, `rank_8/`, and `rank_16/`.
- Phi AdaLoRA: `results/fine_tuning/phi4/phi_adalora_complete/target_rank_8/`.
- Each run includes fold-level evaluation artifacts; combined results provide pooled metrics and document outcomes.
- Rank-8 pooled comparison: `results/fine_tuning/phi4/rank_8/combined_results/pooled_30doc_comparison.csv`.
- AdaLoRA pooled evaluation: `results/fine_tuning/phi4/phi_adalora_complete/target_rank_8/combined_results/evaluation.json`.
