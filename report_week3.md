# Pilot – Week 3 Report

Localizing topic drift in computer-science documents

## 1 Goal and setup

Week 2 completed the 30-document pilot. This week runs the three traditional baselines from Phase 2: Anchor similarity, TextTiling, and PELT. The dataset is unchanged: six documents each for abrupt, gradual, entity, stance, and clean text. There are 24 drift documents and six clean documents. The detectors use the text; the labels are used only for evaluation.

Predictions use zero-based 150-word chunk indices. A drift prediction is counted as localized when it falls within one chunk of the labelled onset. A clean document is correct when the method returns no alarm. Overall success counts correctly localized drift documents and correctly accepted clean documents together.

Environment. Local, 20 October 2026. Anchor and PELT use the pretrained embedding model `BAAI/bge-small-en-v1.5`. TextTiling uses NLTK 3.10.3. A Python 3.13 environment with `ruptures` 1.1.10 was installed for PELT after installation failed under Python 3.14. The saved PELT results do not independently verify the original notebook runtime versions. No LLM judge was run this week.

## 2 What was finished this week

All three methods were run on all 30 documents. PELT was evaluated with three penalties as an exploratory sensitivity analysis. No detector was trained on the pilot labels.

**Anchor similarity.** Documents are divided into complete 150-word chunks; the incomplete final chunk is discarded. Each chunk is embedded, and the average embedding of the first three chunks is the anchor. Cosine similarity measures each chunk's similarity to that anchor. The calibration window contains `max(2, round(0.20 * number_of_chunks))` scores. The threshold is the calibration mean minus three standard deviations, using NumPy's default standard deviation. The first score below this threshold after the calibration window becomes the prediction; otherwise the method returns no alarm.

**TextTiling.** NLTK processes the full original text with paragraph breaks preserved. Settings are `w=20`, `k=10`, block comparison, English stopwords, smoothing width 2, smoothing rounds 1, and cutoff policy `HC`. Returned segment lengths are accumulated into word offsets, then mapped to chunk indices by integer division by 150. The first internal boundary is used as the single drift guess. All boundaries are retained for inspection. This evaluates TextTiling with first-boundary selection, rather than assuming that every topic boundary is injected drift.

**PELT.** The same complete chunks and embedding model used by Anchor produce a sequence of cosine similarities between neighbouring chunks. A document with N chunks produces N−1 scores. PELT uses `model="l2"`, `min_size=2`, and `jump=1`. Penalties 0.01, 0.10, and 0.50 are applied to the raw similarity scores without standardization. The final endpoint returned by the library is removed because it marks the end of the signal. An internal breakpoint at position b is associated with chunk b+1, the right-hand chunk of the first comparison in the new signal segment. The first internal breakpoint supplies the prediction; no internal breakpoint means no alarm.

PELT balances the fit within segments against a penalty for adding segments. It therefore still requires a sensitivity setting. The three penalties are exploratory choices, not calibrated confidence levels.

## 3 Results and observations

| Method | Drift localized (±1 chunk) | Clean false alarms | Overall success |
| --- | ---: | ---: | ---: |
| Anchor | 1/24 | 3/6 | 13.3% |
| TextTiling, first boundary | 0/24 | 6/6 | 0.0% |
| PELT, penalty 0.01 | 2/24 | 0/6 | 26.7% |
| PELT, penalty 0.10 | 0/24 | 0/6 | 20.0% |
| PELT, penalty 0.50 | 0/24 | 0/6 | 20.0% |

*Table 1: Pilot comparison. Overall success is (localized drift documents + correctly accepted clean documents) / 30.*

| Method | Correct onset | Wrong location | No alarm on drift | Correctly accepted clean |
| --- | ---: | ---: | ---: | ---: |
| Anchor | 1 | 15 | 8 | 3 |
| TextTiling, first boundary | 0 | 24 | 0 | 0 |
| PELT, penalty 0.01 | 2 | 13 | 9 | 6 |
| PELT, penalty 0.10 | 0 | 0 | 24 | 6 |
| PELT, penalty 0.50 | 0 | 0 | 24 | 6 |

*Table 2: Outcomes separated by localization and absence of an alarm. Clean false alarms are shown in Table 1.*

**Anchor.** The one localized onset is `doc_0004`: predicted chunk 31, gold chunk 30. The original summary's 23 “missed” drift documents combine 15 wrong-location alarms with eight absent alarms. These are separated in the shared evaluator. Short documents provide few calibration scores, and the opening contributes to both the reference and calibration; these are possible limitations, not established explanations for every failure.

**TextTiling.** Every first boundary falls in chunk 0 or 1. In `doc_0001`, the first boundary at word 109 separates an introduction to scheduling from scheduling goals. A later boundary exactly matches the labelled onset at word 1221, where the text changes to PostgreSQL services. This shows how the first-boundary rule can select an ordinary subtopic transition before the injected drift.

At least one TextTiling boundary falls within one chunk of the gold onset in all 24 drift documents. This 100% candidate coverage is not localization accuracy: the algorithm also generates many boundaries in clean documents, and the diagnostic does not penalize extra boundaries.

**PELT.** Penalty 0.01 localizes `doc_0001` and `doc_0002`, both abrupt examples. Predictions are chunks 7 and 6, against gold chunks 8 and 5. Both pass through the one-chunk tolerance; neither is an exact chunk match. Thirteen other drift documents receive wrong-location alarms, and nine receive none. Penalties 0.10 and 0.50 produce no alarms on any document, so their 20% overall success comes entirely from the six clean documents.

Several long documents share first predictions at chunk 20 or chunk 40 under penalty 0.01. Shared opening material or ordinary transitions may explain this, but the repeated positions have not yet been investigated.

**Detection is different from localization.** Document-level precision, recall, and F1 count an alarm anywhere in a drift document as a true positive. Anchor's document F1 is 74.4%, TextTiling's is 88.9%, and PELT's at penalty 0.01 is 76.9%. TextTiling obtains its high value by flagging every document, while PELT's 100% document precision means that all 15 alarms are on drift documents, not that all 15 locate the onset. Onset localization and clean false alarms are therefore the main comparison in Table 1.

The pilot does not establish general superiority. PELT at penalty 0.01 has the highest observed localization count, but only two successes. Six clean examples are also too few to establish a reliable false-alarm rate. Choosing a penalty based on these results would require confirmation on separate documents.

## 4 Files

| Path | Role |
| --- | --- |
| `src/notebooks/traditional_methods.ipynb` | Baseline implementations, learning examples, shared evaluation, and recorded outputs |
| `results/baselines/anchor_guesses.json` | Anchor predictions |
| `results/baselines/anchor.json` | Original Anchor evaluation and settings |
| `results/baselines/texttiling_guesses.json` | TextTiling predictions, all boundary offsets, and run metadata |
| `results/baselines/pelt_guesses.json` | First guesses for all three PELT penalties and configuration details |
| `results/baselines/pelt.json` | Shared evaluation for all three PELT penalties |
| `results/comparisons/method_comparison.md` | Comparison of Anchor, TextTiling, PELT, adjacent similarity, CUSUM, and NER-Jaccard, with the decision rule for each method |
| `results/baselines/additional_baselines_20261103T141843Z_c8d1dce9.json` | Adjacent similarity, CUSUM, and NER-Jaccard predictions and evaluation |
| `src/notebooks/cheap_detectors.ipynb` | Implementation of those three detectors |

The PELT files were reconstructed from the notebook's saved prediction output, and their evaluation was recomputed with the notebook evaluator and current manifest. Full similarity sequences and additional breakpoints were not printed and are not included in these files. The newer shared Anchor and TextTiling evaluation is displayed in the notebook; a separate TextTiling evaluation JSON has not been saved.

