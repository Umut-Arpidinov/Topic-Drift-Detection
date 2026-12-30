# Seven-model comparison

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
