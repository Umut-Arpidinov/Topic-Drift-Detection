"""Cheap local-context feature extractor using cached BAAI/bge-small-en-v1.5 and NLTK."""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import nltk
import numpy as np
from sentence_transformers import SentenceTransformer

from src.localization.data import PilotData, ROOT, load_pilot_data

FEATURES_CACHE_PATH = ROOT / "results" / "localization" / "cheap_features.json"

POSITION_FREE_FEATURES = [
    "anchor_sim",
    "anchor_delta",
    "anchor_z",
    "moving_anchor_sim",
    "moving_anchor_delta",
    "adjacent_sim",
    "adjacent_z",
    "cusum_adj",
    "cusum_anchor",
    "local_min_adj_drop",
    "lexical_jaccard_adj",
    "lexical_jaccard_anchor",
    "ner_jaccard_adj",
    "ner_jaccard_anchor",
    "stance_crit_rate",
    "stance_shift_anchor",
    "stance_shift_prev",
]

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "more", "most", "no", "not", "of",
    "on", "or", "other", "our", "out", "over", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "use", "used", "using", "was", "we", "were",
    "what", "when", "where", "which", "while", "who", "will", "with", "would",
}

CRITICAL_STANCE_TERMS = {
    "flaw", "flaws", "trap", "tax", "slow", "slower", "slows", "cost", "costly", "costs",
    "vulnerable", "vulnerability", "vulnerabilities", "fragile", "overhead", "bottleneck",
    "bottlenecks", "poor", "poorly", "fail", "fails", "failure", "failures", "weak",
    "weakness", "weaknesses", "risk", "risks", "risky", "burden", "inefficient",
    "inefficiency", "broken", "limit", "limitation", "limitations", "problem", "problems",
    "problematic", "hazard", "hazards", "pitfall", "pitfalls", "worse", "worst", "waste",
    "wasted", "drawback", "drawbacks", "critique", "criticize", "criticized", "criticism",
    "inadequate", "unreliable", "inflexible", "complex", "complexity", "error-prone",
    "expensive", "suffer", "suffers", "degrade", "degrades", "degradation", "harm",
    "harmful", "danger", "dangerous", "failings", "shortcoming", "shortcomings",
    "unnecessary", "impossible", "hinder", "hinders", "hindered", "congest", "congests",
}

SUPPORTIVE_STANCE_TERMS = {
    "efficient", "efficiency", "reliable", "reliability", "fast", "faster", "robust",
    "effective", "effectively", "advantage", "advantages", "benefit", "benefits",
    "beneficial", "optimal", "optimally", "improve", "improves", "improved", "strength",
    "strengths", "strong", "secure", "scalable", "flexible", "elegant", "simple",
    "simplicity", "useful", "valuable", "success", "successful", "successfully", "proven",
    "practical", "well-suited", "ideal", "widely", "essential", "speed", "speeds",
}

WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]*")


def _get_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except (LookupError, OSError):
        return FALLBACK_STOPWORDS


def _content_tokens(text: str, stopset: set[str]) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text) if len(w) > 2 and w.lower() not in stopset}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _stance_score(text: str) -> float:
    words = [w.lower() for w in WORD_RE.findall(text)]
    if not words:
        return 0.0
    crit = sum(1 for w in words if w in CRITICAL_STANCE_TERMS)
    supp = sum(1 for w in words if w in SUPPORTIVE_STANCE_TERMS)
    return (crit - supp) / len(words)


def _load_saved_entity_chunks(pilot: PilotData) -> dict[str, list[set[str]]] | None:
    """Load saved NLTK entity_names per chunk if lengths match all 30 current docs."""
    ab_path = ROOT / "results" / "baselines" / "additional_baselines_20261103T141843Z_c8d1dce9.json"
    if not ab_path.is_file():
        return None
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    ec = ab.get("entity_chunks", {})
    if set(ec) != set(pilot.chunks):
        return None
    for doc_id, chunks in pilot.chunks.items():
        if len(ec[doc_id]) != len(chunks):
            return None
    return {
        doc_id: [set(item.get("entity_names", [])) for item in ec[doc_id]]
        for doc_id in pilot.chunks
    }


class _EntityExtractor:
    """Reusable NLTK named-entity extractor with saved-baseline and regex fallbacks."""

    def __init__(self, pilot: PilotData) -> None:
        self.backend = "capitalized_regex"
        self.saved_entities: dict[str, list[set[str]]] | None = None
        self.tagger = None
        try:
            nltk.data.find("taggers/averaged_perceptron_tagger_eng")
            nltk.data.find("chunkers/maxent_ne_chunker_tab")
            from nltk.tag import PerceptronTagger
            tagger = PerceptronTagger()
            _ = nltk.ne_chunk(tagger.tag(["PostgreSQL", "runs"]), binary=False)
            self.tagger = tagger
            self.backend = "nltk_ne_chunk"
        except (LookupError, OSError):
            saved = _load_saved_entity_chunks(pilot)
            if saved is not None:
                self.saved_entities = saved
                self.backend = "saved_nltk_entity_chunks"

    def extract_doc(self, doc_id: str, chunks: list[str]) -> list[set[str]]:
        if self.saved_entities is not None:
            return self.saved_entities[doc_id]
        return [self.extract(c) for c in chunks]

    def extract(self, text: str) -> set[str]:
        if self.tagger is None:
            return set(re.findall(r"\b[A-Z][a-zA-Z0-9-]{2,}(?:\s+[A-Z][a-zA-Z0-9-]{2,})*", text))
        entities: set[str] = set()
        for sent in re.split(r"(?<=[.!?])\s+", text):
            tokens = re.findall(r"[A-Za-z0-9_.-]+", sent)
            if not tokens:
                continue
            tagged = self.tagger.tag(tokens)
            tree = nltk.ne_chunk(tagged, binary=False)
            for node in tree:
                if hasattr(node, "label"):
                    name = " ".join(tok for tok, _ in node.leaves()).strip().lower()
                    name = re.sub(r"\s+", " ", name)
                    if name:
                        entities.add(name)
        return entities


def _cosine(u: np.ndarray, v: np.ndarray) -> float:
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(u, v) / denom)


def _normalized_mean(vecs: np.ndarray) -> np.ndarray:
    m = np.mean(vecs, axis=0)
    norm = float(np.linalg.norm(m))
    return m / norm if norm > 1e-12 else m


def extract_all_features(pilot: PilotData, force: bool = False) -> dict[str, Any]:
    """Compute and cache per-chunk features for all 30 documents using offline models."""
    if FEATURES_CACHE_PATH.is_file() and not force:
        cached = json.loads(FEATURES_CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("feature_names") == POSITION_FREE_FEATURES and len(cached.get("documents", {})) == 30:
            return cached

    model = SentenceTransformer("BAAI/bge-small-en-v1.5", local_files_only=True)
    stopset = _get_stopwords()
    ner = _EntityExtractor(pilot)

    docs_out: dict[str, list[dict[str, Any]]] = {}
    for doc_id in sorted(pilot.chunks):
        chunks = pilot.chunks[doc_id]
        n = len(chunks)
        embs = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
        embs = np.asarray(embs, dtype=np.float64)

        anchor_vec = _normalized_mean(embs[: pilot.reference_chunks])
        anchor_sims = [float(np.dot(embs[i], anchor_vec)) for i in range(n)]

        adj_sims = [1.0] + [float(np.dot(embs[i], embs[i - 1])) for i in range(1, n)]

        moving_sims: list[float] = []
        for i in range(n):
            if i == 0:
                moving_sims.append(1.0)
            else:
                prev_mean = _normalized_mean(embs[max(0, i - 3) : i])
                moving_sims.append(_cosine(embs[i], prev_mean))

        cal_end_anchor = max(pilot.reference_chunks + 1, round(0.20 * n))
        cal_anchor_scores = anchor_sims[:cal_end_anchor]
        mu_anc = float(np.mean(cal_anchor_scores))
        sd_anc = max(float(np.std(cal_anchor_scores)), 1e-3)

        cal_end_adj = max(3, round(0.20 * (n - 1)) + 1)
        cal_adj_scores = adj_sims[1:cal_end_adj]
        mu_adj = float(np.mean(cal_adj_scores))
        sd_adj = max(float(np.std(cal_adj_scores)), 1e-3)

        cusum_adj = [0.0] * n
        cusum_anchor = [0.0] * n
        s_adj = 0.0
        s_anc = 0.0
        for i in range(1, n):
            s_adj = max(0.0, s_adj + (mu_adj - adj_sims[i] - 0.5 * sd_adj) / sd_adj)
            cusum_adj[i] = s_adj
            s_anc = max(0.0, s_anc + (mu_anc - anchor_sims[i] - 0.5 * sd_anc) / sd_anc)
            cusum_anchor[i] = s_anc

        toks = [_content_tokens(c, stopset) for c in chunks]
        anchor_toks = set().union(*toks[: pilot.reference_chunks])
        ents = ner.extract_doc(doc_id, chunks)
        anchor_ents = set().union(*ents[: pilot.reference_chunks])
        stance_rates = [_stance_score(c) for c in chunks]
        anchor_stance = float(np.mean(stance_rates[: pilot.reference_chunks]))

        rows: list[dict[str, Any]] = []
        for i in range(n):
            prev_adj_window = adj_sims[max(1, i - 3) : i]
            local_med = statistics.median(prev_adj_window) if prev_adj_window else adj_sims[i]
            prev_stance = float(np.mean(stance_rates[max(0, i - 3) : i])) if i > 0 else stance_rates[0]

            rows.append(
                {
                    "chunk_index": i,
                    "rel_pos": i / n,
                    "anchor_sim": anchor_sims[i],
                    "anchor_delta": (anchor_sims[i] - anchor_sims[i - 1]) if i > 0 else 0.0,
                    "anchor_z": (anchor_sims[i] - mu_anc) / sd_anc,
                    "moving_anchor_sim": moving_sims[i],
                    "moving_anchor_delta": (moving_sims[i] - moving_sims[i - 1]) if i > 0 else 0.0,
                    "adjacent_sim": adj_sims[i],
                    "adjacent_z": (adj_sims[i] - mu_adj) / sd_adj,
                    "cusum_adj": cusum_adj[i],
                    "cusum_anchor": cusum_anchor[i],
                    "local_min_adj_drop": min(0.0, adj_sims[i] - local_med),
                    "lexical_jaccard_adj": _jaccard(toks[i], toks[i - 1]) if i > 0 else 1.0,
                    "lexical_jaccard_anchor": _jaccard(toks[i], anchor_toks),
                    "ner_jaccard_adj": _jaccard(ents[i], ents[i - 1]) if i > 0 else 1.0,
                    "ner_jaccard_anchor": _jaccard(ents[i], anchor_ents),
                    "stance_crit_rate": stance_rates[i],
                    "stance_shift_anchor": stance_rates[i] - anchor_stance,
                    "stance_shift_prev": stance_rates[i] - prev_stance,
                }
            )
        docs_out[doc_id] = rows

    payload = {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "ner_backend": ner.backend,
        "feature_names": POSITION_FREE_FEATURES,
        "documents": docs_out,
    }
    FEATURES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEATURES_CACHE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    pilot_data = load_pilot_data()
    res = extract_all_features(pilot_data, force=True)
    print(f"Extracted features for {len(res['documents'])} docs in {time.perf_counter() - t0:.2f}s (NER: {res['ner_backend']})")
