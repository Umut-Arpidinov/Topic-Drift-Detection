# Pilot method comparison

Same 30 documents and the same manifest as the later LLM table. Predictions use zero-based 150-word chunk indices. A drift prediction is localized when it falls within one chunk of the labelled onset. A clean document is correct when the method returns no alarm. Overall success is (localized drift documents + correctly accepted clean documents) / 30.

These detector files were saved against the document bytes recorded with the TextTiling run. Those bytes match each other and the manifest, and they do not match the later document files used for the LLM comparison. The onset labels are unchanged. The rows below are comparable with one another. They are not a rerun on the LLM texts.

Document F1 counts an alarm anywhere in a drift document as detection. A high document F1 can come from alarming often in the wrong place.

| Method | Localized /24 | Wrong location | No alarm /24 | Clean false alarms /6 | Document F1 | Overall success |
|---|---:|---:|---:|---:|---:|---:|
| Anchor | 1 | 15 | 8 | 3 | 74.4% | 13.3% |
| Adjacent similarity | 4 | 12 | 8 | 3 | 74.4% | 23.3% |
| CUSUM | 5 | 10 | 9 | 1 | 75.0% | 33.3% |
| TextTiling, first boundary | 0 | 24 | 0 | 6 | 88.9% | 0.0% |
| NER-Jaccard | 1 | 20 | 3 | 5 | 84.0% | 6.7% |
| PELT, penalty 0.01 | 2 | 13 | 9 | 0 | 76.9% | 26.7% |
| PELT, penalty 0.10 | 0 | 0 | 24 | 0 | — | 20.0% |
| PELT, penalty 0.50 | 0 | 0 | 24 | 0 | — | 20.0% |

Penalties 0.10 and 0.50 never alarm, so document F1 is undefined. Their 20% overall success is the six clean documents.

## Localization by gold drift type

Counts are localized documents out of six.

| Type | Anchor | Adjacent | CUSUM | TextTiling | NER-Jaccard | PELT 0.01 |
|---|---:|---:|---:|---:|---:|---:|
| abrupt | 1 | 2 | 3 | 0 | 1 | 2 |
| gradual | 0 | 1 | 1 | 0 | 0 | 0 |
| entity | 0 | 0 | 0 | 0 | 0 | 0 |
| stance | 0 | 1 | 1 | 0 | 0 | 0 |

PELT at penalties 0.10 and 0.50 localizes none of these. No method localizes an entity drift. CUSUM is the only method here that localizes at least one document in abrupt, gradual, and stance.

## What each method does

**Anchor.** Each complete 150-word chunk is embedded with `BAAI/bge-small-en-v1.5`. The anchor is the average embedding of the first three chunks. Every later chunk is compared with that anchor by cosine similarity. The threshold is the mean of the first 20% of scores, minus three standard deviations. The first later score below that threshold is the guess. This looks for a cumulative departure from the opening, not for a single sharp boundary.

**Adjacent similarity.** The signal is the cosine similarity between each pair of neighbouring chunk embeddings. The first 20% of those scores set a threshold at their mean minus three standard deviations. The first later pair that falls below the threshold supplies the guess, placed on the right-hand chunk. A single ordinary dip can alarm. It does not accumulate evidence the way CUSUM does.

**CUSUM.** The input is the same adjacent-similarity sequence. The first 20% of scores estimate a normal level. After that window, each drop below the calibration mean, beyond a small allowance of 0.5 standard deviations, is added to a running sum. The sum cannot go below zero. An alarm fires when the sum reaches five calibration standard deviations. The guess is the right-hand chunk of that comparison. CUSUM is meant to ignore one mild dip and alarm when low similarity persists.

**TextTiling.** NLTK looks for lexical breaks in the original text, with paragraph breaks kept. The settings are block comparison, `w=20`, `k=10`, English stopwords, smoothing width 2, one smoothing round, and the `HC` cutoff. The first boundary is converted from a word offset to a chunk index. That first-boundary rule is what this row evaluates. Later boundaries are stored and are not used as the guess.

**NER-Jaccard.** NLTK named-entity chunks are extracted from each chunk. Adjacent chunks are compared by the Jaccard overlap of their entity-name sets. After the first 20% of comparisons, the first transition where both sides contain at least one entity and the overlap is exactly zero becomes the guess. Mentions are case-folded, and repeated names count once. A threshold on partial overlap was not used: the saved rule is zero overlap only. The zero-overlap choice was made after inspecting this pilot, so this row is more exploratory than the fixed similarity rules.

**PELT.** The same adjacent-similarity sequence is treated as a one-dimensional signal. `ruptures` PELT uses an L2 cost, `min_size=2`, and `jump=1`. The penalty controls how many change-points are worth adding. The library's final endpoint is removed because it only marks the end of the signal. The first remaining breakpoint is mapped to the chunk on its right. Penalties 0.01, 0.10, and 0.50 are sensitivity checks, not values tuned on a held-out set.

## What the numbers say

CUSUM has the highest overall success in this table, 33.3%: 5 localized drift documents and 5 of 6 clean documents accepted. Adjacent similarity localizes 4 and accepts 3 clean documents. Anchor localizes only `doc_0004` and raises 3 clean false alarms. PELT at penalty 0.01 localizes two abrupt documents and accepts every clean document, which is why its overall success is 26.7% despite fewer localized onsets than CUSUM.

TextTiling and NER-Jaccard show the opposite pattern. Both alarm on most documents, so document F1 looks strong: 88.9% and 84.0%. TextTiling's first boundary is always in the wrong place, including every clean document, so overall success is 0%. NER-Jaccard localizes one abrupt document and false-alarms on 5 of 6 clean documents. Detection is not localization.

Entity drift is the shared failure. Adjacent similarity, CUSUM, Anchor, TextTiling, NER-Jaccard, and PELT each localize 0 of 6 entity documents. NER-Jaccard was the method expected to use entity names directly, and it still places 5 entity alarms in the wrong chunk and misses one. A change of the central entity is not the same as a named-entity set dropping to zero overlap.

Gradual drift is also weak. CUSUM and adjacent similarity each localize 1 of 6. PELT at 0.01 localizes none and gives no alarm on 4 of the 6. A slow change often stays inside the calibration band, or the first alarm lands well before the labelled onset.

The higher PELT penalties are not competitive detectors on this pilot. They never alarm. Their success score is only the clean-document rate.

No penalty, threshold, or NER rule was chosen on a separate document set. CUSUM's allowance and alarm level, and NER-Jaccard's zero-overlap rule, were fixed while inspecting this same pilot. Those two rows can describe this run. They do not yet estimate performance on new documents.
