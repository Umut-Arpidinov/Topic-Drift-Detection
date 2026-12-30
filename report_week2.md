# Pilot – Week 2 Report

Localizing topic drift in computer-science documents

## 1 Goal and setup

Week 1 left 18 documents: abrupt and gradual were read and marked checked, and the six entity documents were built but not yet read. This week finishes the pilot set of 30. The setup is unchanged. A short document has 1,000–2,000 words, a medium document 3,000–6,000, and a long document 8,000–15,000. Drift begins at a paragraph boundary, between 15% and 85% of the words. The detector sees only the text. The label stays separate.

Environment. Local, 13 October 2026. Rewrites use Grok 4.7. No external API key was used.

## 2 What was finished this week

The six entity documents were read at the paragraph before the onset and at the onset paragraph, and marked checked. Six stance documents and six clean documents were built, read, and marked checked. Every length class now has two documents of each type.

| Type | Built | Human-checked |
| --- | ---: | ---: |
| Abrupt | 6 | 6 |
| Gradual | 6 | 6 |
| Entity | 6 | 6 |
| Stance | 6 | 6 |
| Clean | 6 | 6 |
| **Total** | **30** | **30** |

*Table 1: Status at the end of week 2. Abrupt and gradual were already checked in week 1.*

**Entity (checked this week).** One topic is kept. From the onset, the named thing changes and the details are rewritten to fit the new name. Prompt id: `entity_v1`. Lengths are 1,474, 1,434, 5,341, 4,906, 8,846, and 8,653 words.

| Doc | Swap | Onset |
| --- | --- | ---: |
| doc_0013 | B-tree becomes an LSM-tree | 0.815 |
| doc_0014 | TCP becomes QUIC | 0.816 |
| doc_0015 | PostgreSQL becomes MongoDB | 0.807 |
| doc_0016 | DNS becomes Consul | 0.818 |
| doc_0017 | TCP becomes QUIC (full article) | 0.821 |
| doc_0018 | Connected-car computers become the Boeing 787 core system | 0.828 |

*Table 2: Entity documents.*

**Stance.** One topic is kept. From the onset, every paragraph is rewritten so the judgment flips from supportive to critical. The concepts stay. Prompt id: `stance_v1`. All six were read at the flip. Lengths are 1,443, 1,495, 3,831, 4,813, 8,756, and 8,477 words.

| Doc | Topic | Onset |
| --- | --- | ---: |
| doc_0019 | Cryptography | 0.817 |
| doc_0020 | Neural network | 0.811 |
| doc_0021 | Virtual memory | 0.839 |
| doc_0022 | B-tree | 0.799 |
| doc_0023 | TCP | 0.829 |
| doc_0024 | Computer security | 0.846 |

*Table 3: Stance documents.*

**Clean.** The document stays on one topic. The label has `drift` false and `onset` null. Two documents are Wikipedia prose cut at a paragraph boundary. Four were generated (`clean_v1`: SQL injection, compiler optimization, distributed consensus, file systems), so a change in writing style is not by itself a sign of drift. All six were read through.

| Doc | Source | Words |
| --- | --- | ---: |
| doc_0025 | Denial-of-service attack (Wikipedia) | 1,451 |
| doc_0026 | SQL injection (generated) | 1,110 |
| doc_0027 | Cryptography (Wikipedia) | 4,992 |
| doc_0028 | Compiler optimization (generated) | 4,647 |
| doc_0029 | Distributed consensus (generated) | 8,134 |
| doc_0030 | File systems (generated) | 8,168 |

*Table 4: Clean documents.*

## 3 Files

Week 1's builders are unchanged. This week adds `src/builders/build_stance.py`, `src/builders/build_clean.py`, `data/generated`, and `data/stance_jobs`. `data/docs` now holds all 30 documents, with one label each and one line each in `data/manifest.jsonl`.

`python src/build_clean.py check` repeats the automatic checks for every document: paragraph count, word count inside the length class, onset fraction, and no headings, lists, or empty paragraphs.

## 4 Next: traditional detectors on the pilot

The next step is Phase 2. Three baseline detectors run on the 30 documents, before any language-model judge.

1. **Anchor similarity.** Compare each 150-word chunk with the opening (the first 2–3 chunks). From the first 20% of the document, take the mean and standard deviation of that score. Flag a drift where the score falls below mean minus three standard deviations. This catches a cumulative departure and is the cheap baseline for abrupt and gradual drift.
2. **TextTiling.** Find boundaries from word overlap between neighbouring blocks, using NLTK's TextTiling or the same block-scoring method. This tests a lexical method against the embedding methods. It is expected to be weak on entity and stance drift, where the words stay similar.
3. **PELT.** Treat the sequence of similarities between neighbouring chunks as a series, and use the `ruptures` library to find the change-point that minimises the cost. This replaces a hand-set threshold with a computed breakpoint.

Log the random seed, the prompt id, and the model version for every run. The language-model judge comes after these three have a results table.
