# Full-pilot LLM comparison

Updated 6 November 2026. Same 30 documents; first inconsistent chunk; zero-based indices; localization tolerance ±1 chunk.

| Model | Localized /24 | Wrong location | No alarm /24 | Clean false alarms /6 | Document F1 | Overall success |
|---|---:|---:|---:|---:|---:|---:|
| Gemma | 5 | 16 | 3 | 4 | 85.7% | 23.3% |
| Qwen3:8B | 10 | 12 | 2 | 2 | 91.7% | 46.7% |
| Llama3.1:8B | 0 | 24 | 0 | 6 | 88.9% | 0.0% |
| Phi-4 Mini | 4 | 20 | 0 | 5 | 90.6% | 16.7% |
| Mistral 7B | 4 | 17 | 3 | 6 | 82.4% | 13.3% |
| Nemotron 3 Nano 4B | 7 | 16 | 1 | 2 | 93.9% | 36.7% |

Document F1 counts an alarm anywhere in a drift document as detection. Overall success counts localized drift documents plus correctly accepted clean documents.

## Localization by gold drift type

| Type | Gemma /6 | Qwen /6 | Llama /6 | Phi /6 | Mistral /6 | Nemotron /6 |
|---|---:|---:|---:|---:|---:|---:|
| abrupt | 2 | 3 | 0 | 2 | 1 | 2 |
| gradual | 1 | 3 | 0 | 1 | 1 | 1 |
| entity | 2 | 3 | 0 | 1 | 1 | 2 |
| stance | 0 | 1 | 0 | 0 | 1 | 2 |

## Per-document comparison

| Document | Type | Gold | Gemma | Qwen | Llama | Phi | Mistral | Nemotron | Gemma outcome | Qwen outcome | Llama outcome | Phi outcome | Mistral outcome | Nemotron outcome |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| doc_0001 | abrupt | 8 | 8 | 8 | 3 | 8 | — | 8 | localized | localized | wrong_location | localized | no_alarm | localized |
| doc_0002 | abrupt | 5 | 6 | 5 | 3 | 5 | 5 | 5 | localized | localized | wrong_location | localized | localized | localized |
| doc_0003 | abrupt | 15 | 4 | 5 | 3 | 5 | 3 | 4 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0004 | abrupt | 30 | 5 | 5 | 3 | 7 | 4 | 4 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0005 | abrupt | 47 | 10 | 47 | 3 | 8 | 38 | 12 | wrong_location | localized | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0006 | abrupt | 73 | 33 | 44 | 3 | 3 | 5 | 44 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0007 | gradual | 8 | 9 | 9 | 3 | 3 | 9 | 9 | localized | localized | wrong_location | wrong_location | localized | localized |
| doc_0008 | gradual | 7 | 9 | 8 | 3 | 7 | — | 9 | wrong_location | localized | wrong_location | localized | no_alarm | wrong_location |
| doc_0009 | gradual | 22 | 24 | 10 | 3 | 12 | 12 | 9 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0010 | gradual | 24 | 7 | 10 | 3 | 10 | 7 | 10 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0011 | gradual | 48 | 10 | 47 | 3 | 8 | 38 | 12 | wrong_location | localized | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0012 | gradual | 47 | 39 | 44 | 3 | 3 | 5 | 44 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0013 | entity | 8 | 8 | 8 | 3 | 5 | 8 | 8 | localized | localized | wrong_location | wrong_location | localized | localized |
| doc_0014 | entity | 7 | — | 8 | 3 | 8 | — | — | no_alarm | localized | wrong_location | localized | no_alarm | no_alarm |
| doc_0015 | entity | 28 | 29 | 20 | 3 | 3 | 14 | 28 | localized | wrong_location | wrong_location | wrong_location | wrong_location | localized |
| doc_0016 | entity | 26 | 5 | 5 | 3 | 7 | 4 | 4 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0017 | entity | 48 | 10 | 47 | 3 | 8 | 38 | 12 | wrong_location | localized | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0018 | entity | 47 | 39 | 44 | 3 | 3 | 5 | 44 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0019 | stance | 7 | — | — | 3 | 5 | 8 | 6 | no_alarm | no_alarm | wrong_location | wrong_location | localized | localized |
| doc_0020 | stance | 8 | — | — | 3 | 3 | 3 | 8 | no_alarm | no_alarm | wrong_location | wrong_location | wrong_location | localized |
| doc_0021 | stance | 21 | 4 | 5 | 3 | 5 | 3 | 4 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0022 | stance | 25 | 15 | 15 | 3 | 5 | 9 | 15 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0023 | stance | 48 | 10 | 47 | 3 | 8 | 38 | 12 | wrong_location | localized | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0024 | stance | 47 | 39 | 44 | 3 | 3 | 5 | 44 | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location | wrong_location |
| doc_0025 | clean | — | — | — | 3 | 3 | 3 | — | clean_correct | clean_correct | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_correct |
| doc_0026 | clean | — | — | — | 3 | — | 3 | — | clean_correct | clean_correct | clean_false_alarm | clean_correct | clean_false_alarm | clean_correct |
| doc_0027 | clean | — | 10 | — | 3 | 5 | 12 | 6 | clean_false_alarm | clean_correct | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm |
| doc_0028 | clean | — | 10 | — | 3 | 23 | 4 | — | clean_false_alarm | clean_correct | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_correct |
| doc_0029 | clean | — | 10 | 6 | 3 | 6 | 7 | 6 | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm |
| doc_0030 | clean | — | 20 | 27 | 3 | 33 | 3 | — | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_false_alarm | clean_correct |

## Verification and limitations

- Qwen and Llama: all 913 eligible judgments verified against local document hashes, reconstructed request hashes, configuration fingerprints, strict response fields, and normal completion; duplicate/missing judgments rejected.
- Llama combines its two setup judgments with its JSONL log. Qwen uses configuration.json and qwen_judgments.jsonl. Gemma values are carried forward from its saved full-pilot evaluation.
- All use the same opening-reference prompt. Qwen, Llama, Phi, Mistral, and Nemotron 3 Nano 4B use Ollama Q4_K_M with JSON schema output; Gemma uses llama.cpp Q8_0. These are configuration comparisons, not controlled estimates of architecture alone.
- Gemini remains partial and is excluded from this full-pilot table. DeepSeek has no recovered full evaluation.
- This small, inspected pilot is exploratory. Localization by gold drift type does not measure predicted type accuracy.
- Inconsistent chunk judgments: Qwen 193/913; Llama 913/913.

- Phi: all 913 judgments independently verified using the same checks; the recomputed predictions and metrics match the uploaded evaluation. Its two setup responses are included once. Synthetic diagnostics and the extra setup checkpoint are excluded.
- Phi flags 426/913 chunks. All 20 wrong-location alarms precede the gold onset. Its six synthetic diagnostic requests passed but do not measure benchmark accuracy.

- Mistral: all 913 judgments independently verified; 195/913 chunks flagged. Recomputed metrics and predictions match the uploaded evaluation. All 17 wrong-location alarms are early.

- Nemotron 3 Nano 4B: all 913 judgments independently verified; 208/913 chunks flagged. Recomputed metrics and predictions match the uploaded Kaggle evaluation. Ollama Q4_K_M, thinking disabled, JSON schema. 15 of 16 wrong-location alarms precede the gold onset; doc_0008 is two chunks late. The incomplete OpenRouter Nemotron 3 Ultra run is a separate experiment and is excluded.

## Matched comparison including Gemini

Only the 17 documents completed by all seven models: doc_0001–doc_0016 and doc_0025. There are 16 drift documents and 1 clean document. Partial doc_0017 is excluded.

| Model | Localized | Wrong location | No alarm | Clean false alarms | Overall success |
|---|---:|---:|---:|---:|---:|
| Gemini 3.5 Flash-Lite | 8/16 (50.0%) | 8 | 0 | 0/1 | 52.9% |
| Gemma | 5/16 (31.2%) | 10 | 1 | 0/1 | 35.3% |
| Qwen3:8B | 8/16 (50.0%) | 8 | 0 | 0/1 | 52.9% |
| Llama3.1:8B | 0/16 (0.0%) | 16 | 0 | 1/1 | 0.0% |
| Phi-4 Mini | 4/16 (25.0%) | 12 | 0 | 1/1 | 23.5% |
| Mistral 7B | 3/16 (18.8%) | 10 | 3 | 1/1 | 17.6% |
| Nemotron 3 Nano 4B | 5/16 (31.2%) | 10 | 1 | 0/1 | 35.3% |

Gemini has 500 usable judgments, including 1 recovered by removing exact outer Markdown fences. Raw responses remain unchanged; recovery is not strict-format success. Gemini uses prompt-only JSON instructions; the other six models enforce schemas. No stance documents and only one clean document are represented, so this subset cannot establish full-pilot superiority.

### Matched per-document predictions

| Document | Gold | Gemini | Gemma | Qwen | Llama | Phi | Mistral | Nemotron |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| doc_0001 | 8 | 8 | 8 | 8 | 3 | 8 | — | 8 |
| doc_0002 | 5 | 5 | 6 | 5 | 3 | 5 | 5 | 5 |
| doc_0003 | 15 | 5 | 4 | 5 | 3 | 5 | 3 | 4 |
| doc_0004 | 30 | 5 | 5 | 5 | 3 | 7 | 4 | 4 |
| doc_0005 | 47 | 47 | 10 | 47 | 3 | 8 | 38 | 12 |
| doc_0006 | 73 | 22 | 33 | 44 | 3 | 3 | 5 | 44 |
| doc_0007 | 8 | 9 | 9 | 9 | 3 | 3 | 9 | 9 |
| doc_0008 | 7 | 9 | 9 | 8 | 3 | 7 | — | 9 |
| doc_0009 | 22 | 24 | 24 | 10 | 3 | 12 | 12 | 9 |
| doc_0010 | 24 | 25 | 7 | 10 | 3 | 10 | 7 | 10 |
| doc_0011 | 48 | 51 | 10 | 47 | 3 | 8 | 38 | 12 |
| doc_0012 | 47 | 22 | 39 | 44 | 3 | 3 | 5 | 44 |
| doc_0013 | 8 | 8 | 8 | 8 | 3 | 5 | 8 | 8 |
| doc_0014 | 7 | 8 | — | 8 | 3 | 8 | — | — |
| doc_0015 | 28 | 28 | 29 | 20 | 3 | 3 | 14 | 28 |
| doc_0016 | 26 | 5 | 5 | 5 | 3 | 7 | 4 | 4 |
| doc_0025 | — | — | — | — | 3 | 3 | 3 | — |
