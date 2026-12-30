# Pilot – Week 4 Report

Additional detectors and zero-shot LLM comparisons

Updated 5 November 2026

## 1 Goal and experimental setup

This week extends the three traditional baselines from the previous report with adjacent similarity, CUSUM, and NER-Jaccard. All three additional methods were evaluated on the full pilot. The zero-shot LLM pipeline now has complete Gemma, Qwen, Llama, Phi, and Mistral evaluations; Gemini remains partial. Qwen has the highest observed localization and overall success among the completed configurations reported here. The seven-model comparison and selection of five models have not yet been completed.

The dataset remains unchanged: 30 documents, comprising six abrupt, six gradual, six entity, six stance, and six clean documents. There are ten documents in each length class. Text is split into complete 150-word chunks, giving 1,003 chunks. Incomplete trailing chunks are discarded. Predictions use zero-based chunk indices. A drift onset is localized when the predicted chunk is within ±1 of the labelled onset. A clean document is correctly accepted when no alarm is returned.

The local environment uses Python 3.13.14, NumPy 2.5.4, sentence-transformers 6.1.0, NLTK 3.10.3, and ruptures 1.1.10. Embedding-based signals use `BAAI/bge-small-en-v1.5`. The Gemini client uses `google-genai` 2.34.0. Gold labels are excluded from detector inputs and used for evaluation and diagnostic inspection. The pilot has been inspected during development, so it is exploratory data rather than an untouched final test set.

## 2 Additional cheap detectors

**Adjacent similarity.** For $N$ chunks, cosine similarities between consecutive embeddings form a sequence of $N-1$ scores. Score $i$ compares chunks $i$ and $i+1$. The first $m=\max(2,\operatorname{round}(0.20N))$ scores provide a calibration mean $\mu$ and population standard deviation $\sigma$. The first subsequent score below $\mu-3\sigma$ triggers an alarm at chunk $i+1$. Otherwise, the detector returns no alarm. The opening comparisons are excluded from prediction. Short documents can have only two calibration scores, making this reference potentially unstable.

**CUSUM.** A one-sided cumulative sum is applied to the same adjacent-similarity sequence. Using the same calibration window, the allowance is $k=0.5\sigma$ and the alarm threshold is $h=5\sigma$. Starting from zero after calibration, the statistic is

$$S_i = \max(0,\, S_{i-1} + \mu - x_i - k).$$

The first $S_i > h$ produces an alarm at chunk $i+1$. This reports the alarm position, without retrospectively estimating an earlier onset. Near-zero calibration variability raises an error rather than silently substituting a scale. The chosen multipliers are exploratory settings; they do not establish a calibrated false-alarm rate.

**NER-Jaccard.** NLTK's pretrained English part-of-speech tagger and multiclass named-entity chunker extract names sentence by sentence. Names are case-folded, whitespace-normalized, and reduced to sets; all predicted entity categories are retained. Consecutive sets $A$ and $B$ are compared using $|A\cap B|/|A\cup B|$. The first transition after the opening window with two nonempty sets and zero overlap supplies the prediction. Comparisons with either set empty are skipped by the alarm rule. Both-empty comparisons have undefined similarity. This zero-overlap rule was selected after pilot inspection and is recorded as an exploratory choice.

Reusing the NLTK tagger and chunker instances removed repeated model initialization during extraction. A checked chunk produced identical mentions before and after this implementation change. The original raw responses and extracted entities were retained.

## 3 Full-pilot baseline results

| Method | Localized /24 | Clean alarms /6 | Overall success |
| --- | ---: | ---: | ---: |
| Anchor | 1 | 3 | 13.3% |
| TextTiling, first boundary | 0 | 6 | 0.0% |
| PELT, penalty 0.01 | 2 | 0 | 26.7% |
| PELT, penalty 0.10 | 0 | 0 | 20.0% |
| PELT, penalty 0.50 | 0 | 0 | 20.0% |
| Adjacent similarity | 4 | 3 | 23.3% |
| CUSUM on adjacent similarity | 5 | 1 | 33.3% |
| NER-Jaccard, zero overlap | 1 | 5 | 6.7% |

*Table 1: All methods evaluated on the same 30-document pilot. Overall success is (localized drift documents + correctly accepted clean documents)/30. Original baseline results are carried forward from Week 3.*

| Drift type | Adjacent | CUSUM | NER-Jaccard |
| --- | ---: | ---: | ---: |
| Abrupt | 2/6 | 3/6 | 1/6 |
| Gradual | 1/6 | 1/6 | 0/6 |
| Entity | 0/6 | 0/6 | 0/6 |
| Stance | 1/6 | 1/6 | 0/6 |

*Table 2: Onset localization by drift type for the additional methods.*

CUSUM has the highest observed overall success among these configurations, but only five of 24 drift onsets are localized. Relative to adjacent thresholding, it reduces clean false alarms from three to one. The methods were not compared at matched false-alarm rates, and these small-sample results do not establish general superiority.

Adjacent thresholding localizes four onsets using the first crossing. Considering any eligible crossing gives coverage of nine of 24 onsets. Thus, five documents contain a useful later candidate hidden by an early alarm. This diagnostic is not accuracy: it uses gold locations to identify suitable candidates and does not penalize extra crossings.

NER-Jaccard yields 20 wrong-location alarms, all before the labelled onset, and misses three drift documents. Ordinary entity turnover frequently produces zero overlap. In `doc_0015`, the onset transition has Jaccard similarity 0.0833, while 13 earlier transitions have equally low or lower overlap. Across the pilot, 145 of 771 monitored comparisons (18.8%) are skipped because at least one entity set is empty. Every document nevertheless has some eligible entity comparisons.

Document detection must be distinguished from localization. NER-Jaccard obtains document-level F1 of 84.0%, although it localizes only one onset and falsely alarms on five clean documents. An alarm anywhere in a drift document counts as a document-level true positive, even at the wrong location.

## 4 Zero-shot Gemini experiment

The first model is `gemini-3.5-flash-lite`, accessed through the Gemini API free tier. Each independent request supplies the first three chunks (450 words) as the reference opening and one later chunk (150 words). No worked examples are included and no model parameters are trained. The prompt defines topic, entity, and stance changes, while excluding ordinary elaboration, related examples, and writing-style differences as sufficient evidence of drift.

The prompt identifier is `opening_consistency_zero_shot_v1`. Responses must contain exactly `consistent`, `drift_type`, and `confidence`. Temperature is zero and the output limit is 512 tokens. Provider-enforced structured output is not enabled, allowing strict JSON instruction following to be measured. Confidence is self-reported and has not been calibrated. Abrupt/gradual describe how drift develops, whereas topic/entity/stance describe what changes.

The first eligible chunk judged inconsistent supplies the document prediction. All eligible chunks are collected, including those after the first alarm. A document is scored only when all required judgments are usable. Missing or invalid responses are not interpreted as no drift. The first three reference chunks are not independently judged, so this setup cannot detect drift inside the reference opening. There are 913 eligible judgments in total.

The resumable runner saves each response immediately, including raw output, model version, timing, token usage, request hashes, and status. It waits five seconds between new requests. Processing stopped when the API reported the project's 500-request daily limit.

### 4.1 Partial results at the reporting cutoff

There are 500 usable judgments: 499 strictly valid JSON responses and one response recovered by removing an exact outer Markdown code fence. The original fenced response remains a strict-format failure. Seventeen documents are complete; `doc_0017` has 30 of 55 required judgments and is excluded from document-level scoring. There are 413 judgments remaining.

| Category | Complete documents | Localized | Wrong location |
| --- | ---: | ---: | ---: |
| Abrupt | 6/6 | 3/6 | 3/6 |
| Gradual | 6/6 | 2/6 | 4/6 |
| Entity | 4/6 | 3/4 | 1/4 |
| Stance | 0/6 | --- | --- |
| Clean | 1/6 | 1 correctly accepted; 0 false alarms | --- |

*Table 3: Partial Gemini evaluation. All 16 completed drift documents receive an alarm; eight alarms localize the onset.*

On exactly those 16 drift documents and one clean document, Gemini localizes 8/16 onsets, CUSUM 4/16, adjacent similarity 3/16, and NER-Jaccard 1/16. Each accepts the one clean document. This is a matched-subset comparison, not a comparison of partial Gemini results against full-pilot baseline percentages. Sequential processing leaves no completed stance examples and only one clean example, so the subset is not representative of the full pilot.

### 4.2 Observed failure case

For `doc_0003`, the gold onset is chunk 15, but Gemini first flags chunk 5. Chunks 5 and 6 discuss cache memory in the historical development and definition of virtual memory. They appear to be related elaboration rather than the injected topic change. Gemini accepts chunks 7--14 and flags chunks 15--26, including the actual onset. Nevertheless, the official first-alarm prediction remains chunk 5, ten chunks early.

The absence of preceding local context may contribute to this error, but that explanation has not been tested. Confidence is 0.95 for both the early alarms and the onset-chunk alarm. Similarly, `doc_0004` has an isolated early flag at chunk 5 before sustained flags from its gold onset at chunk 30. The prompt and decision rule were kept unchanged after inspecting these failures.

## 5 Completed open-model evaluations

Gemma, Qwen3:8B, and Llama 3.1:8B each have 913 judgments covering all 30 documents. They use the same opening-reference prompt, 150-word chunks, three reference chunks, first-alarm prediction rule, and ±1-chunk tolerance. Qwen and Llama run through Ollama on a Kaggle Tesla T4 GPU with Q4_K_M quantization, a 4,096-token active context, temperature zero, a 512-token output cap, and schema-constrained JSON. Qwen explicitly disables thinking; Llama does not advertise thinking capability and no reasoning output was observed. Gemma uses Q8_0 quantization through llama.cpp, with thinking disabled and schema-constrained output. These backend and quantization differences limit attribution of performance differences to the model alone.

The uploaded Qwen configuration and log, and Llama checkpoint and log, were re-evaluated locally. Each contains exactly 913 unique valid judgments. Verification checks document hashes, reconstructed request hashes, experiment fingerprints, normal completion, response field types and consistency, and complete eligible-chunk coverage. Llama's two setup judgments are combined with 911 logged judgments. Gold labels are consulted only after document predictions are constructed. Gemma results below are carried forward from its saved full-pilot evaluation.

| Method | Localized /24 | Clean alarms /6 | Doc. F1 | Success |
| --- | ---: | ---: | ---: | ---: |
| Adjacent | 4 | 3 | 74.4% | 23.3% |
| CUSUM | 5 | 1 | 75.0% | 33.3% |
| NER-Jaccard | 1 | 5 | 84.0% | 6.7% |
| Gemma | 5 | 4 | 85.7% | 23.3% |
| Qwen3:8B | 10 | 2 | 91.7% | 46.7% |
| Llama 3.1:8B | 0 | 6 | 88.9% | 0.0% |
| Phi-4 Mini | 4 | 5 | 90.6% | 16.7% |
| Mistral 7B | 4 | 6 | 82.4% | 13.3% |

*Table 4: Full-pilot comparison. Document F1 rewards an alarm anywhere in a drift document; success requires localization or correct acceptance of a clean document. Gemini is excluded because its coverage is incomplete.*

| Gold drift type | Gemma /6 | Qwen /6 | Llama /6 |
| --- | ---: | ---: | ---: |
| Abrupt | 2 | 3 | 0 |
| Gradual | 1 | 3 | 0 |
| Entity | 2 | 3 | 0 |
| Stance | 0 | 1 | 0 |

*Table 5: Onset localization grouped by gold drift type, not accuracy of the model's predicted drift-type label.*

**Qwen.** Ten drift documents are localized, twelve receive wrong-location alarms, and two receive no alarm. Four of six clean documents are correctly accepted. All twelve wrong-location predictions precede the gold onset. Qwen flags 193 of 913 chunks. Its 41.7% localization rate improves on Gemma's 20.8%, while clean false alarms fall from four to two. CUSUM still has fewer clean false alarms (one). The final 903-request Qwen batch took 746.7 seconds, approximately 0.83 seconds per judgment, as reported in the notebook output.

**Llama.** Every one of the 913 chunk judgments is inconsistent. Consequently, the first-alarm prediction is chunk 3 for all 30 documents. All 24 drift documents have wrong-location predictions and all six clean documents receive false alarms. This configuration has zero localization and zero overall success despite document F1 of 88.9%. Strict JSON validity therefore does not establish meaningful discrimination. The cause of the all-drift behavior remains unresolved; prompt/template interaction and schema effects should be investigated separately without replacing this baseline result. The initial request took 97.75 seconds, dominated by loading and first-prompt processing; a subsequent ten-request batch averaged 0.97 seconds per judgment. These timings are descriptive, not a controlled hardware benchmark.

**DeepSeek feasibility test.** A distilled DeepSeek-R1 8B configuration produced valid responses with thinking enabled and a 2,048-token output budget. A ten-request batch averaged 14.67 seconds per judgment. Twelve valid setup/batch judgments were reported in chat, but the Kaggle session files were not recovered. No full-pilot DeepSeek accuracy result is claimed. The partial Gemini results above retain their earlier reporting cutoff and are not compared directly with full-pilot percentages.

### 5.1 Matched comparison including Gemini

To include Gemini without treating missing predictions as negative judgments, all six LLMs are compared on the same 17 fully processed documents: `doc_0001`--`doc_0016` and `doc_0025`. The partially processed `doc_0017` is excluded. Gemini's 500 usable judgments were re-read from its checkpoint and log; one exact outer Markdown fence was removed for evaluation while preserving the original response and its strict-format failure.

| Model | Localized /16 | Wrong location | Clean alarms /1 | Success /17 |
| --- | ---: | ---: | ---: | ---: |
| Gemini 3.5 Flash-Lite | 8 | 8 | 0 | 52.9% |
| Gemma | 5 | 10 | 0 | 35.3% |
| Qwen3:8B | 8 | 8 | 0 | 52.9% |
| Llama 3.1:8B | 0 | 16 | 1 | 0.0% |
| Phi-4 Mini | 4 | 12 | 1 | 23.5% |
| Mistral 7B | 3 | 10 | 1 | 17.6% |

*Table 6: Matched-document comparison. Gemma has one no-alarm drift document and Mistral has three; the other models have none.*

Gemini and Qwen tie on aggregate localization and overall success on this subset, although their per-document predictions differ. This subset includes six abrupt, six gradual, four entity, no stance, and only one clean document. It cannot establish full-pilot equivalence or a reliable clean false-alarm comparison. Gemini uses prompt-only JSON instructions, whereas the other models use schema enforcement; response-format success is therefore not a controlled comparison. The complete 30-document results remain separate from these matched-subset results.

### 5.2 Phi-4 Mini addition

Phi-4 Mini 3.8B (Ollama, Q4_K_M) completes the fourth full-pilot LLM evaluation, bringing the matched comparison including partial Gemini to five models. It uses the same prompt and schema with temperature zero, 4,096 context tokens, and a 512-token output limit. All 913 judgments were verified against the saved configuration, reconstructed request hashes, local document hashes, and strict response validation. Recomputed predictions and metrics match the uploaded evaluation. The two setup judgments are included exactly once; the extra setup checkpoint and synthetic diagnostics are excluded.

Phi localizes 4/24 onsets: two abrupt, one gradual, one entity, and no stance onsets. All twenty wrong-location predictions precede the gold onset. It flags 426 of 913 chunks and raises false alarms on five of six clean documents. Despite document F1 of 90.6%, localization and overall success are only 16.7%. On the matched Gemini subset, Phi localizes 4/16 onsets, has twelve wrong-location alarms, and falsely alarms on the sole clean document, for 23.5% overall success.

Six synthetic diagnostic requests tested identical text, ordinary elaboration, and obvious topic change with and without schema enforcement. All passed, demonstrating that Phi is not unconditionally predicting drift on these examples. These checks do not establish benchmark accuracy or isolate the cause of its early alarms. The reported final 901-request batch took 600.7 seconds (0.67 seconds per judgment), excluding initial model-loading overhead. Raw benchmark logs and diagnostic files remain unchanged.

### 5.3 Mistral 7B addition

Mistral 7B (reported 7.2B parameters, Q4_K_M quantization) completes the fifth full-pilot LLM evaluation. It uses the same opening-reference prompt, schema-constrained output, temperature zero, 4,096-token context, and 512-token output cap. All 913 unique judgments were independently verified from the setup checkpoint and raw log using document hashes, reconstructed request hashes, configuration fingerprints, and strict response validation. Recomputed metrics and predictions agree with the uploaded evaluation.

Mistral localizes four onsets, one of each drift type. Seventeen predictions are at the wrong location, all before the gold onset, and three drift documents receive no alarm. All six clean documents receive false alarms. It flags 195 of 913 chunks. Document F1 is 82.4%, localization is 16.7%, and overall success is 13.3%. On the 17-document matched subset, it localizes three onsets, makes ten wrong-location predictions, misses three drift documents, and falsely alarms on the one clean document, yielding 17.6% overall success.

The final 901-request batch took 1,102.2 seconds (1.22 seconds per judgment), as reported by the notebook. Although the setup test correctly accepted chunk 8 of the clean document `doc_0025`, its first alarm is at chunk 3. This illustrates why an isolated correct chunk judgment does not imply correct document-level detection. Five models now have full evaluations and Gemini remains partial; the planned seven-model benchmark and top-five selection are not complete.

## 6 Saved artifacts and next steps

The additional baseline settings, predictions, evaluations, similarity signals, entity mentions, and input hashes are saved in:

- `results/baselines/additional_baselines_20261103T141843Z_c8d1dce9.json`

The first 12 Gemini judgments are stored in a setup checkpoint, and subsequent attempts are appended to the corresponding JSONL log:

- `results/models/gemini/gemini_setup_20261103T183046Z_772735a0.json`
- `results/models/gemini/gemini_setup_20261103T183046Z_772735a0_judgments.jsonl`

The setup checkpoint reconstructs request hashes at save time. Later requests record hashes and timestamps during execution. Exact embedding-model revision and NLTK resource hashes were not captured in the additional-baseline run, limiting exact reproduction of those resources.

The uploaded Qwen and Llama results have been evaluated into the following artifacts:

- `results/models/qwen/qwen_evaluation.json`
- `results/models/llama/llama_evaluation.json`
- `results/models/phi/phi_evaluation.json`
- `results/models/mistral/mistral_evaluation.json`
- `results/comparisons/llm_full_pilot_comparison.md`
- `results/comparisons/llm_full_pilot_document_comparison.csv`
- `results/comparisons/llm_matched_subset_comparison.md`
- `results/comparisons/llm_matched_document_comparison.csv`
- `results/models/gemini/gemini_partial_evaluation.json`
- `results/scripts/evaluate_uploaded_llms.py`

The script regenerates both evaluations and the comparison tables from the uploaded records. Raw logs are preserved. The exact model digests and generation settings remain in the original configuration/checkpoint files. No new inference requests were needed for this update.

Next, complete Gemini's pending judgments when quota permits and benchmark further accessible model families before selecting five models. Investigate Llama's all-drift behavior as a separate configuration experiment and examine Qwen's early alarms. Compare partial models only on shared, fully processed documents. Preserve downloaded checkpoints during future Kaggle runs. Additional plots and breakdowns by length and applicable topical distance remain to be produced.

The learned cheap filter, few-shot and context experiments, model ensembles, confidence calibration, and larger-dataset preparation remain future work. Training and calibration require separate development and evaluation data, with document-level separation and checks for shared source material. The current pilot should not be presented as an untouched final test set. Phases 3 and 4 remain in progress.
