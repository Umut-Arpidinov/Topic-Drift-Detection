# Pilot – Week 1 Report

Localizing topic drift in computer-science documents

## 1 Goal and setup

The detector receives one continuous document and must answer two questions: has the text moved away from its opening topic, and where did that move begin? The pilot builds the documents and stores the answer in a separate label. The detector never sees the label.

The pilot is 30 documents in computer science, ten in each length class: short (1,000–2,000 words), medium (3,000–6,000), and long (8,000–15,000). Drift, when it exists, begins at a paragraph boundary and between 15% and 85% of the words. Paragraphs are joined by a single blank line. The text has no heading or list that would reveal the injection point. Position is stored as a paragraph index, a word offset, a chunk index (150 words), and a fraction of the document.

Environment. Local, 6 October 2026. Rewrites use Grok 4.7. No external API key was used.

## 2 Materials

Eleven Wikipedia articles were cleaned into prose paragraphs: headings, lists, and trailing reference sections were removed, and the paragraph order was kept. The articles cover databases (B-tree, PostgreSQL), networking (TCP, DNS), operating systems (process scheduling, virtual memory), machine learning (linear regression, neural networks), and security (cryptography, computer security, denial of service). Word counts were written to a length table so each document could be cut, at a paragraph boundary, into its length class.

For abrupt and gradual drift, *near* means databases paired with operating systems. *Far* means any other cross-topic pair. Two articles from the same topic are not spliced together.

## 3 What was built

Eighteen of the thirty documents are built. Twelve have been read and marked `human_checked`. The six entity documents pass the automatic checks and still need that reading.

| Type | Built | Human-checked | Still to build |
| --- | ---: | ---: | ---: |
| Abrupt | 6 | 6 | 0 |
| Gradual | 6 | 6 | 0 |
| Entity | 6 | 0 | 0 |
| Stance | 0 | 0 | 6 |
| Clean | 0 | 0 | 6 |
| **Total** | **18** | **12** | **12** |

*Table 1: Status at the end of week 1.*

Each length class already has six documents: two abrupt, two gradual, and two entity.

**Abrupt.** The opening of one article continues with paragraphs from a second article. The foreign text does not start at that article's first paragraph. The join is only a paragraph break. All six were read around the join. Lengths are 1,485, 1,499, 4,058, 5,974, 9,423, and 14,093 words.

| Doc | Pair | Distance | Onset |
| --- | --- | --- | ---: |
| doc_0001 | Process scheduling, then PostgreSQL | near | 0.822 |
| doc_0002 | Linear regression, then TCP | far | 0.593 |
| doc_0003 | Virtual memory, then B-tree | near | 0.569 |
| doc_0004 | DNS, then neural networks | far | 0.775 |
| doc_0005 | TCP, then cryptography | far | 0.751 |
| doc_0006 | Computer security, then process scheduling | far | 0.786 |

*Table 2: Abrupt documents.*

**Gradual.** One article is kept. From the onset, successive paragraphs are rewritten so a second topic takes a larger share: 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, then 1.0. Later paragraphs, if any, are entirely the new topic. The onset is the first paragraph whose mix is 0.2. The label stores the schedule and `transition_end`. Prompt id: `gradual_v1`. All six were read at the first mixed paragraph and at the first fully new paragraph.

| Doc | From, toward | Distance | Onset |
| --- | --- | --- | ---: |
| doc_0007 | PostgreSQL toward process scheduling | near | 0.792 |
| doc_0008 | TCP toward linear regression | far | 0.760 |
| doc_0009 | Process scheduling toward B-tree | near | 0.828 |
| doc_0010 | Linear regression toward DNS | far | 0.841 |
| doc_0011 | TCP toward cryptography | far | 0.836 |
| doc_0012 | Computer security toward PostgreSQL | far | 0.839 |

*Table 3: Gradual documents.*

**Entity.** One topic is kept. From the onset, the named thing changes and the technical details are rewritten so they fit the new name. The label stores `entity_swap`. Prompt id: `entity_v1`. These six are not yet marked human-checked. The check is to read the paragraph before the onset and the onset paragraph.

| Doc | Swap | Onset |
| --- | --- | ---: |
| doc_0013 | B-tree becomes an LSM-tree | 0.815 |
| doc_0014 | TCP becomes QUIC | 0.816 |
| doc_0015 | PostgreSQL becomes MongoDB | 0.807 |
| doc_0016 | DNS becomes Consul | 0.818 |
| doc_0017 | TCP becomes QUIC (full article) | 0.821 |
| doc_0018 | Connected-car computers become the Boeing 787 core system | 0.828 |

*Table 4: Entity documents.*

## 4 Files

| Path | Role |
| --- | --- |
| `data/raw`, `data/clean` | Source articles and cleaned prose |
| `data/docs` | The 18 documents the detector will see |
| `data/labels` | One JSON answer key per document |
| `data/manifest.jsonl` | One line per document |
| `src/builders/prepare_raw.py` | Clean articles and write the length table |
| `src/builders/build_abrupt.py`, `src/builders/build_gradual.py`, `src/builders/build_entity.py` | Build those three sets |

Each builder checks paragraph count, word count against the length class, onset fraction, empty paragraphs, headings, and list items. The gradual and entity builders also reject a missing rewrite.

## 5 What remains

1. Read the six entity documents at the onset and mark them checked.
2. Build six stance documents: the topic stays, and from the onset the judgment flips from supportive to critical.
3. Build six clean documents, with no drift, mixing Wikipedia text and generated text.
4. Run the automatic check on all 30 documents.
5. Plot the anchor-similarity curve for one document of each type, then run the first detector and break the scores down by type and length.
