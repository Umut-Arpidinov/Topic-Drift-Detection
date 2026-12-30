# Pilot – Week 5 Report

Supervised and parameter-efficient fine-tuning for drift detection

Updated 19 November 2026

## 1 Goal and progress

This week investigates whether fine-tuning improves drift detection while preserving the original document structure, inference inputs, and first-alarm detection rule. Phase 5, full fine-tuning of a lightweight encoder, is complete according to the recorded notebook outputs. The fixed-rank Qwen3-8B experiments in Phase 6 are now complete across both folds at ranks 4, 8, and 16. Phase 7 AdaLoRA is also complete for Qwen across both folds. Nemotron fine-tuning remains outstanding, and Phase 8 synthesis is preliminary pending the remaining experiments and plots.

Among the completed two-fold Qwen configurations, rank 16 has the highest observed overall success: 60.0%, compared with 46.7% for the matched untuned baseline. It localizes 13/24 drift onsets and falsely flags 1/6 clean documents, compared with 11/24 and 3/6 for the baseline. The gain represents two additional localized drift documents and two additional correctly accepted clean documents. AdaLoRA matches the untuned baseline at 46.7% overall success, with no changes to chunk consistency or drift-type decisions. These are exploratory pilot results, not evidence of general superiority.

## 2 Dataset, folds, and fixed detection protocol

The dataset remains the 30-document pilot: six abrupt, six gradual, six entity, six stance, and six clean documents, with ten documents in each length class. Documents are split into complete, non-overlapping 150-word chunks; incomplete trailing chunks are discarded. The first three chunks form a fixed reference opening, and each later chunk is judged independently against it. There are 913 eligible judgments across the pilot.

Two source-grouped folds keep related source material together. Each training and evaluation split contains 15 documents: three of each document category. The second fold reverses the assignments, so every document is evaluated once per completed configuration.

| Fold | Train documents | Train chunks | Test documents | Test chunks |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 15 | 484 | 15 | 429 |
| Fold 2 | 15 | 429 | 15 | 484 |

The split audit reported no shared source titles or identical complete chunks across training and evaluation sides. Only two source groups contain drift documents, which limits the diversity of this evaluation. The 913 chunks are correlated within documents and source groups, not 913 independent test cases.

For Qwen, the original prompt, opening reference, JSON schema, and first-alarm rule remain unchanged. The response contains `consistent`, `drift_type`, and `confidence`. The first eligible chunk judged inconsistent supplies the document prediction, using zero-based chunk indices. No smoothing or confidence threshold is applied. Gold labels are excluded from inference prompts.

An onset is localized when its prediction is within one chunk of the gold onset. Document-level precision, recall, and F1 instead count any alarm on a drift document as a true positive, including an alarm at the wrong location. Clean false-alarm rate (FAR) is the fraction of clean documents receiving an alarm. Overall success is the number of localized drift documents plus correctly accepted clean documents, divided by all documents. FAR is undefined in drift-only subgroups; localization is undefined for clean-only subgroups.

## 3 Supervision and training configuration

Chunk targets follow the saved weak onset-label policy. Clean documents and pre-onset chunks receive `none`; post-onset chunks receive the document drift category. Abrupt and gradual drift map to `topic`. These are labels derived from document annotations rather than independent human annotations of every chunk, which is particularly relevant to gradual transitions.

| Fold | None | Topic | Entity | Stance |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 training | 397 | 49 | 18 | 20 |
| Fold 2 training | 354 | 44 | 18 | 13 |

Approximately 82% of training targets are `none`. For Qwen, only the JSON prefix containing the consistency decision and drift category is supervised. Prompt tokens are masked from the loss, and no confidence or end-of-sequence targets are assigned. Each training example contributes 13 supervised tokens. Generated confidence values remain uncalibrated.

ModernBERT-base was trained end-to-end for three epochs with 149,607,940 trainable parameters. Qwen3-8B uses QLoRA: the base model is frozen in 4-bit NF4 format with double quantization, and adapters are trained on the query and value projections in all 36 layers, giving 72 adapted modules. Each fold starts from the original base checkpoint with a fresh adapter.

| Setting | Qwen configuration |
| --- | --- |
| Fixed LoRA ranks and alpha | Ranks 4, 8, 16; alpha equals twice the rank |
| Adapter dropout | 0.05 |
| Epochs and seed | Three epochs; seed 42 |
| Optimizer | AdamW; learning rate 0.0001; weight decay 0.01 |
| Batch configuration | Microbatch 1; gradient accumulation 8 |
| Schedule | Linear decay; approximately 10% warmup |
| Gradient clipping | Maximum norm 1.0 |
| Precision | FP16 autocast with gradient scaling |
| Optimizer updates | 183 in Fold 1; 162 in Fold 2 |
| Checkpoint selection | Final epoch, fixed before evaluation |

AdaLoRA uses the same frozen NF4 base, Q/V modules, folds, targets, optimizer settings, seed, and three-epoch duration. It starts at rank 12 per module and targets an average rank of 8: a global budget reduction from 864 to 576 across 72 modules. Alpha is 16, dropout is 0.05, the importance-score coefficients beta1 and beta2 are both 0.85, and the orthogonality regularization weight is 0.5. Allocation is updated every optimizer update, after the optimizer step and before clearing gradients, using unscaled, clipped gradients. The initial and final fixed-budget periods are each 19 updates in Fold 1 and 17 in Fold 2; final allocation is fixed at updates 164 and 145 respectively.

The 72 `ranknum` scaling scalars are explicitly frozen at 12. Reload checks confirmed that both exported adapters retain that denominator and scaling 16 despite different per-module ranks. Each fold starts from a fresh adapter, and checkpoints retain full-shaped training tensors, optimizer state, random-number states, and the rank allocator state. AdaLoRA differs from fixed rank 8 in initialization, regularization, and its larger initial budget as well as adaptive allocation; this is not an isolated test of allocation alone.

The experiments ran on Kaggle using one Tesla T4 GPU per run, although two were available. The runtime used Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 4.57.6, PEFT 0.21.2, bitsandbytes 0.50.2, and lm-format-enforcer 0.11.3. The Qwen checkpoint revision is `b968826d9c46dd6066d109eabc6255188de91218`.

Evaluation reloads the original quantized base with the saved adapter, uses greedy decoding with thinking disabled, enforces the JSON schema, and caps generation at 512 tokens within a 4,096-token context limit. Model defaults are explicitly prevented from enabling sampling. Invalid responses are not treated as clean predictions. The untuned NF4 baseline uses matched settings; it is the direct comparison for fine-tuning, rather than the earlier Ollama quantization/backend configuration.

## 4 Completed two-fold results

| Method | Precision | Recall | F1 | Localized /24 | Clean alarms /6 | Success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ModernBERT full fine-tuning* | Undefined | 0.0% | 0.0% | 0 | 0 | 20.0% |
| Untuned Qwen NF4 | 88.5% | 95.8% | 92.0% | 11 | 3 | 46.7% |
| Qwen rank 4 | 91.7% | 91.7% | 91.7% | 10 | 2 | 46.7% |
| Qwen rank 8 | 92.0% | 95.8% | 93.9% | 12 | 2 | 53.3% |
| Qwen rank 16 | 95.8% | 95.8% | 95.8% | 13 | 1 | 60.0% |
| Qwen AdaLoRA, target 8 | 88.5% | 95.8% | 92.0% | 11 | 3 | 46.7% |

*The encoder row comes from the supplied notebook outputs. Encoder artifacts are not present in the uploaded fine-tuning directory at this reporting cutoff. Qwen rows are supported by the uploaded evaluation files.*

ModernBERT predicted `none` for all 913 held-out chunks. It missed all 24 drift documents and correctly accepted all six clean documents. Its zero FAR therefore reflects an absence of alarms, not a useful sensitivity-specificity trade-off. This is the outcome of this supervised baseline configuration, not a demonstrated ceiling for encoder performance. Majority-class dominance is a plausible contributor, but the results do not isolate its cause.

Rank 4 reduced false alarms from three to two, but localized one fewer onset and missed two drift documents instead of one. Rank 8 localized one more onset than the baseline, retained the baseline's single missed drift document, and reduced false alarms by one. Rank-8 localization is 50.0%, compared with 45.8% for the baseline, while FAR falls from 50.0% to 33.3%.

| Method | Fold 1 localized /12 | Fold 1 clean alarms /3 | Fold 2 localized /12 | Fold 2 clean alarms /3 |
| --- | ---: | ---: | ---: | ---: |
| Untuned Qwen NF4 | 8 | 2 | 3 | 1 |
| Rank 4 | 7 | 1 | 3 | 1 |
| Rank 8 | 9 | 1 | 3 | 1 |
| Rank 16 | 9 | 0 | 4 | 1 |
| AdaLoRA, target 8 | 8 | 2 | 3 | 1 |

Ranks 4 and 8 have the same Fold 2 aggregate outcomes as the baseline. Rank 16 improves localization in both folds relative to the baseline: from eight to nine in Fold 1 and from three to four in Fold 2. Pooled rank-16 localization is 54.2%, FAR is 16.7%, and overall success is 60.0%. It produces ten wrong-location alarms and one missed drift document. Compared with rank 8, it adds one successful localization in Fold 2 and removes one clean false alarm in Fold 1. The two source groups remain markedly different in difficulty.

## 5 Results by drift type and length

The following breakdowns report onset localization, which is the central difficulty hidden by high document-level F1.

| Drift type | Untuned /6 | Rank 4 /6 | Rank 8 /6 | Rank 16 /6 | AdaLoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Abrupt | 3 | 4 | 3 | 3 | 3 |
| Gradual | 3 | 3 | 3 | 3 | 3 |
| Entity | 3 | 3 | 4 | 5 | 3 |
| Stance | 2 | 0 | 2 | 2 | 2 |

Rank 4 improves abrupt localization but loses both successful stance localizations. Rank 16's net localization gain over the baseline is concentrated in entity drift: five of six onsets instead of three. Its localization counts for abrupt, gradual, and stance drift match the baseline. Document-level F1 is 100% for abrupt, gradual, and entity groups under all five Qwen methods, despite these localization differences. Stance F1 is 90.9%, 80.0%, 90.9%, and 90.9% for the baseline and ranks 4, 8, and 16 respectively. These drift-only groups cannot estimate clean FAR.

| Length | Untuned /8 | Rank 4 /8 | Rank 8 /8 | Rank 16 /8 | AdaLoRA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 7 | 6 | 7 | 7 | 7 |
| Medium | 0 | 3 | 2 | 3 | 0 |
| Long | 4 | 1 | 3 | 3 | 4 |

All three fixed-rank adapters improve medium-document localization but reduce long-document localization relative to the baseline. They all remove the baseline's medium clean false alarm. Every configuration accepts both short clean documents. Rank 16 correctly accepts one of the two long clean documents, whereas the baseline and ranks 4 and 8 falsely flag both.

Long-document F1 is 88.9% for the baseline and ranks 4 and 8, despite different localization counts, and increases to 94.1% for rank 16 because of its reduced false alarms. Medium-document F1 rises from 94.1% to 100% with every fixed-rank adapter. Short-document F1 is 93.3%, 85.7%, 93.3%, and 93.3% respectively. Rank 16 therefore improves the pooled result without improving every subgroup. AdaLoRA matches the baseline in every drift-type and length breakdown, including its false alarms and document-level F1.

## 6 Training cost and loss

| Configuration | Trainable parameters | Fold 1 minutes | Fold 2 minutes | Total minutes | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank 4 | 1,916,928 | 113.6 | 100.7 | 214.3 | 12.12 |
| Rank 8 | 3,833,856 | 123.1 | 109.1 | 232.1 | 12.14 |
| Rank 16 | 7,667,712 | 122.5 | 102.0 | 224.5 | 12.20 |
| AdaLoRA, initial allocation | 5,751,648 | 112.5 | 99.8 | 212.3 | 12.26 |

Times exclude checkpoint saving and evaluation. Peak memory is the maximum allocated GPU memory reported for the available folds. The encoder notebook outputs report approximately 24.5 minutes of training across both folds and peak allocated memory of 2.92 GiB, but compare a different architecture, objective, and parameter-update regime. These measurements do not isolate the causal cost of LoRA versus full fine-tuning.

Rank 4 and rank 8 train approximately 0.0234% and 0.0468% of logical model parameters. Rank 16 trains approximately 0.0935% under the same logical counting convention. Its Fold 1 training summary instead reports 0.1623%, because the denominator in that cell counts stored quantized parameter elements. The trainable numerator remains 7,667,712. Logical parameter percentages are used here for consistency; the original summary is preserved. Fold 2 uses the logical convention and reports 0.0935%.

| Run | Epoch 1 loss | Epoch 2 loss | Epoch 3 loss |
| --- | ---: | ---: | ---: |
| Rank 4, Fold 1 | 0.0875 | 0.0231 | 0.0169 |
| Rank 4, Fold 2 | 0.0693 | 0.0208 | 0.0149 |
| Rank 8, Fold 1 | 0.0778 | 0.0188 | 0.0113 |
| Rank 8, Fold 2 | 0.0601 | 0.0164 | 0.0099 |
| Rank 16, Fold 1 | 0.0693 | 0.0149 | 0.0076 |
| Rank 16, Fold 2 | 0.0551 | 0.0139 | 0.0070 |
| AdaLoRA, Fold 1* | 0.9286 | 0.3477 | 0.2476 |
| AdaLoRA, Fold 2* | 0.9208 | 0.3595 | 0.2311 |

*AdaLoRA losses include orthogonality regularization and are not directly comparable with the fixed-rank LoRA losses.*

AdaLoRA initially trains 5,751,648 parameters, approximately 0.0702% of logical model parameters. Its final allocated budget is 576 in each fold, but a rank budget is not a parameter count: Q and V projections have different shapes, and masking does not itself shrink the training optimizer tensors. The initial trainable count is therefore reported separately from final allocation. Peak memory is 12.26 GiB, slightly above the fixed-rank runs; no memory-saving claim follows from the smaller final budget.

Training loss falls in every run, but lower loss does not guarantee better held-out localization. The supervised prefix contains predictable formatting tokens as well as decision tokens, so its loss is not document accuracy. Rank 8 doubles the adapter parameter count relative to rank 4 while increasing observed total training time by about 8.3%; these single-run timings are not a controlled hardware benchmark. Rank 16 takes 224.5 minutes across both folds, slightly less than rank 8 despite its larger adapter; this does not establish that increasing rank makes training faster.

## 7 Completed rank-16 evaluation

Both rank-16 folds are complete: 429 judgments in Fold 1 and 484 in Fold 2, covering all 30 documents exactly once. The combined evaluation contains 913 held-out judgments.

| Rank-16 split | Localized | Wrong location | No alarm | Clean alarms | F1 | Success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 9/12 | 2 | 1 | 0/3 | 95.7% | 80.0% |
| Fold 2 | 4/12 | 8 | 0 | 1/3 | 96.0% | 40.0% |
| Pooled | 13/24 | 10 | 1 | 1/6 | 95.8% | 60.0% |

In Fold 1, rank 16 matches rank 8's nine localized onsets and removes its false alarm on `doc_0030`. It predicts the exact onset for `doc_0017` and `doc_0023`, whereas rank 8 predicts one chunk later; both versions already pass the localization tolerance. Rank 16 still misses `doc_0019` and predicts the wrong locations for `doc_0004` and `doc_0011`.

In Fold 2, rank 16 correctly localizes entity drift in `doc_0015` at chunk 28; the baseline and ranks 4 and 8 alarm at chunk 20. This raises localization from three to four of twelve drift documents. Fold 2 document F1 remains 96.0% because an alarm at either location already counts as a document-level true positive. The clean false alarm on `doc_0029` remains, at chunk 15.

Pooled precision, recall, and F1 are all 95.8%. Overall success increases from 14/30 baseline documents to 18/30, and localization increases from 11/24 to 13/24. Improvements are observed in both folds, but the sample remains too small to establish reliable generalization. In particular, Fold 1's zero FAR represents only three clean documents, and pooled FAR of 16.7% represents one false alarm among six.

## 8 Completed AdaLoRA evaluation and rank allocation

Both folds completed training and held-out evaluation, giving 913 judgments on 30 unique documents. AdaLoRA localizes 11/24 onsets, makes twelve wrong-location predictions, misses one drift document, falsely alarms on three clean documents, and correctly accepts three. Precision is 88.5%, recall is 95.8%, document F1 is 92.0%, localization is 45.8%, FAR is 50.0%, and overall success is 46.7%. These values equal the matched untuned baseline and are below the observed overall success of fixed ranks 8 and 16.

A direct comparison of the uploaded raw judgment logs found zero changed consistency decisions and zero changed drift-type labels across all 913 matching document/chunk keys. All 30 first-alarm predictions also match. Only four confidence values change, from 0.95 to 1.0 at chunk 16 of `doc_0005`, `doc_0011`, `doc_0017`, and `doc_0023`. Confidence does not enter the detector rule, so these changes have no effect on the reported outcomes.

This is a negative result for the tested AdaLoRA configuration. It does not imply that the model weights or logits are identical to the baseline, or that AdaLoRA cannot work on this task. Falling regularized training loss and changed allocation do not establish a useful change in held-out decisions. The cause of this behavior has not been isolated; regularization strength, weak supervision, optimization, and adapter effect size remain diagnostic questions rather than established explanations.

| Fold | Projection | Modules | Allocated rank sum | Mean rank | Min | Max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | Q | 36 | 281 | 7.81 | 4 | 12 |
| Fold 1 | V | 36 | 295 | 8.19 | 4 | 11 |
| Fold 2 | Q | 36 | 296 | 8.22 | 6 | 11 |
| Fold 2 | V | 36 | 280 | 7.78 | 4 | 11 |

Each fold reaches exactly 576 allocated components, averaging rank 8. Fold 1 module ranks range from 4 to 12; Fold 2 ranks range from 4 to 11. V projections receive slightly more budget in Fold 1, while Q projections receive slightly more in Fold 2, so there is no consistent preference for Q or V across folds. The per-layer and per-projection allocation is retained in `rank_allocation_by_layer.csv`. This demonstrates non-uniform budget allocation, not that the allocated components are causally important for detection.

## 9 What I noticed

- Reducing clean false alarms does not necessarily improve onset localization, as rank 4 demonstrates.
- AdaLoRA changes rank allocation but leaves all 913 held-out consistency and drift-type decisions unchanged from the baseline.
- Larger adapters do not improve every drift category or document length uniformly.
- High document-level F1 can coexist with many wrong-location predictions; localization must remain a primary metric.
- Rank 16 gives the best observed pooled results, with gains over the baseline in both folds; entity drift accounts for its net localization gain.

## 10 Artifacts, limitations, and next steps

The report uses the uploaded evaluations and training summaries under `results/fine_tuning/`. The main evaluation sources are:

- `results/fine_tuning/qwen_nf4_baseline/evaluation.json`
- `results/fine_tuning/rank_4/combined_results/evaluation.json`
- `results/fine_tuning/rank_8/combined_results/evaluation.json`
- `results/fine_tuning/rank_16/combined_results/evaluation.json`
- `results/fine_tuning/qwen_adalora_complete/target_rank_8/combined_results/evaluation.json`

Per-fold directories retain configurations, judgment logs, epoch losses, training summaries, and adapter checkpoints. The baseline, all three fixed-rank configurations, and AdaLoRA each cover 30 documents and 913 eligible judgments. The training summaries' `test_evaluated: false` fields describe the moment training ended, not the later evaluation status; separate evaluation files establish completion. Aggregate outcome counts were checked against saved document results for this report, and the rank-16 pooled predictions were checked against both per-fold evaluation files. AdaLoRA consistency, drift-type, and confidence differences were independently recomputed from its 913 raw records against matching baseline records, including prompt-hash agreement. This does not constitute a replay of model inference or a complete revalidation of every serialized token sequence. No new training or inference was performed.

The small pilot, six clean examples, two drift-containing source groups, weak chunk labels, and repeated inspection of evaluation results limit generalization claims. There is no independent validation set for choosing a winning rank. Although final-epoch selection was fixed in advance, selecting a rank from these results still requires confirmation on new data. One document changes pooled localization by 4.2 percentage points, and one clean document changes pooled FAR by 16.7 percentage points. Longer documents offer more opportunities for an early false alarm under the fixed first-alarm rule; this is a possible mechanism, not an isolated causal finding.

The planned Qwen fixed-rank and AdaLoRA experiments are complete. Next, continue the outstanding Nemotron fine-tuning experiments. Preserve this AdaLoRA result; any diagnostic changes to its regularization or optimization should be recorded as a separate exploratory experiment rather than replacing the completed run. Complete the Phase 8 loss-curve and metric plots and compare accuracy, localization, false alarms, runtime, and memory. Expand to new source groups before presenting the selected configuration as a general improvement. Encoder artifacts should also be added to the project so the supervised baseline can be independently reproduced from the saved results.
