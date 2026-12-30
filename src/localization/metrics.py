"""Document-level, localization, segmentation (Pk/WindowDiff), and chunk-level metrics."""
from __future__ import annotations

from collections import Counter
from typing import Any

from sklearn.metrics import roc_auc_score


def compute_pk(n_chunks: int, gold_onset: int | None, pred_onset: int | None) -> float:
    """Compute Beeferman's Pk over chunk boundary slots for single-onset documents."""
    if n_chunks < 2:
        return 0.0
    k = max(1, min(n_chunks - 2, round(n_chunks / 4)))
    if gold_onset is None and pred_onset is None:
        return 0.0

    def same_seg(a: int, b: int, onset: int | None) -> bool:
        if onset is None:
            return True
        return (a < onset) == (b < onset)

    pairs = n_chunks - k
    if pairs <= 0:
        return 0.0
    errors = sum(
        same_seg(i, i + k, gold_onset) != same_seg(i, i + k, pred_onset)
        for i in range(pairs)
    )
    return errors / pairs


def compute_windowdiff(n_chunks: int, gold_onset: int | None, pred_onset: int | None) -> float:
    """Compute Pevzner & Hearst WindowDiff over chunk boundary slots."""
    if n_chunks < 2:
        return 0.0
    k = max(1, min(n_chunks - 2, round(n_chunks / 4)))
    if gold_onset is None and pred_onset is None:
        return 0.0

    # Boundary i (1..n_chunks-1) sits immediately before chunk i.
    def boundaries_in(start: int, end: int, onset: int | None) -> int:
        if onset is None:
            return 0
        return 1 if start < onset <= end else 0

    windows = n_chunks - k
    if windows <= 0:
        return 0.0
    errors = sum(
        boundaries_in(i, i + k, gold_onset) != boundaries_in(i, i + k, pred_onset)
        for i in range(windows)
    )
    return errors / windows


def _safe_div(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def evaluate_predictions(
    preds_by_doc: dict[str, int | None],
    manifest: dict[str, dict[str, Any]],
    doc_ids: list[str] | None = None,
    doc_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate onset predictions with tolerance, MAE, delay, Pk, WindowDiff, and AUROC."""
    ids = sorted(doc_ids) if doc_ids is not None else sorted(manifest)
    counts: Counter[str] = Counter()
    loc_pm2 = 0
    loc_pm3 = 0
    loc_post01 = 0
    abs_errors: list[int] = []
    signed_delays: list[int] = []
    pks: list[float] = []
    wds: list[float] = []

    for doc_id in ids:
        meta = manifest[doc_id]
        n_chunks = int(meta["n_chunks"])
        gold = int(meta["onset"]["chunk"]) if meta["drift"] else None
        guess = preds_by_doc[doc_id]

        pks.append(compute_pk(n_chunks, gold, guess))
        wds.append(compute_windowdiff(n_chunks, gold, guess))

        if gold is None:
            if guess is None:
                counts["clean_correct"] += 1
            else:
                counts["clean_false_alarm"] += 1
        else:
            if guess is None:
                counts["no_alarm"] += 1
            else:
                diff = guess - gold
                adiff = abs(diff)
                abs_errors.append(adiff)
                signed_delays.append(diff)
                if adiff <= 1:
                    counts["localized"] += 1
                else:
                    counts["wrong_location"] += 1
                if adiff <= 2:
                    loc_pm2 += 1
                if adiff <= 3:
                    loc_pm3 += 1
                if 0 <= diff <= 1:
                    loc_post01 += 1

    n_docs = len(ids)
    n_drift = sum(1 for d in ids if manifest[d]["drift"])
    n_clean = n_docs - n_drift
    tp = counts["localized"] + counts["wrong_location"]
    fp = counts["clean_false_alarm"]
    fn = counts["no_alarm"]

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)

    auroc: float | None = None
    if doc_scores is not None and n_drift > 0 and n_clean > 0:
        y_true = [1 if manifest[d]["drift"] else 0 for d in ids]
        y_score = [float(doc_scores[d]) for d in ids]
        auroc = float(roc_auc_score(y_true, y_score))

    return {
        "n_documents": n_docs,
        "n_drift": n_drift,
        "n_clean": n_clean,
        "localized_pm1": counts["localized"],
        "localized_pm2": loc_pm2,
        "localized_pm3": loc_pm3,
        "localized_post01": loc_post01,
        "wrong_location": counts["wrong_location"],
        "no_alarm": counts["no_alarm"],
        "clean_false_alarm": fp,
        "clean_correct": counts["clean_correct"],
        "document_precision": precision,
        "document_recall": recall,
        "document_f1": f1,
        "localization_pm1": _safe_div(counts["localized"], n_drift),
        "localization_pm2": _safe_div(loc_pm2, n_drift),
        "localization_pm3": _safe_div(loc_pm3, n_drift),
        "localization_post01": _safe_div(loc_post01, n_drift),
        "clean_far": _safe_div(fp, n_clean),
        "overall_success": _safe_div(counts["localized"] + counts["clean_correct"], n_docs),
        "mae": _safe_div(sum(abs_errors), len(abs_errors)),
        "mean_delay": _safe_div(sum(signed_delays), len(signed_delays)),
        "mean_pk": _safe_div(sum(pks), len(pks)),
        "mean_windowdiff": _safe_div(sum(wds), len(wds)),
        "auroc": auroc,
    }


def evaluate_chunk_level(
    records: dict[tuple[str, int], dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
    doc_ids: list[str] | None = None,
    reference_chunks: int = 3,
) -> dict[str, Any]:
    """Compute chunk-level P/R/F1, pre-onset FP%, clean FP%, post-onset recall, and window hits."""
    ids = sorted(doc_ids) if doc_ids is not None else sorted(manifest)
    tp = fp = fn = tn = 0
    pre_n = pre_fp = clean_n = clean_fp = post_n = post_tp = 0
    onset_hits = 0
    n_drift = 0

    for doc_id in ids:
        meta = manifest[doc_id]
        n_chunks = int(meta["n_chunks"])
        gold = int(meta["onset"]["chunk"]) if meta["drift"] else None
        if gold is not None:
            n_drift += 1
            if any(
                records[(doc_id, c)]["drift"] == 1
                for c in range(max(reference_chunks, gold - 1), min(n_chunks, gold + 2))
            ):
                onset_hits += 1

        for c in range(reference_chunks, n_chunks):
            pred = records[(doc_id, c)]["drift"]
            is_post = gold is not None and c >= gold
            if is_post:
                post_n += 1
                if pred == 1:
                    tp += 1
                    post_tp += 1
                else:
                    fn += 1
            else:
                if gold is None:
                    clean_n += 1
                    if pred == 1:
                        fp += 1
                        clean_fp += 1
                    else:
                        tn += 1
                else:
                    pre_n += 1
                    if pred == 1:
                        fp += 1
                        pre_fp += 1
                    else:
                        tn += 1

    return {
        "chunk_precision": _safe_div(tp, tp + fp),
        "chunk_recall": _safe_div(tp, tp + fn),
        "chunk_f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "pre_fp_rate": _safe_div(pre_fp, pre_n),
        "clean_fp_rate": _safe_div(clean_fp, clean_n),
        "post_recall": _safe_div(post_tp, post_n),
        "onset_window_hits": onset_hits,
        "n_drift": n_drift,
        "pre_fp_count": pre_fp,
        "pre_total": pre_n,
        "clean_fp_count": clean_fp,
        "clean_total": clean_n,
        "post_tp_count": post_tp,
        "post_total": post_n,
    }


def evaluate_by_subgroups(
    preds_by_doc: dict[str, int | None],
    manifest: dict[str, dict[str, Any]],
    folds: dict[str, dict[str, list[str]]],
    doc_scores: dict[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute evaluations broken down by fold, drift_type, length_class, and distance."""
    all_ids = sorted(manifest)
    out: dict[str, dict[str, Any]] = {
        "by_fold": {},
        "by_drift_type": {},
        "by_length_class": {},
        "by_distance": {},
    }

    for fold_name, split in folds.items():
        out["by_fold"][fold_name] = evaluate_predictions(
            preds_by_doc, manifest, split["test_ids"], doc_scores
        )

    for dtype in sorted({manifest[d]["drift_type"] for d in all_ids}):
        sub = [d for d in all_ids if manifest[d]["drift_type"] == dtype]
        out["by_drift_type"][dtype] = evaluate_predictions(preds_by_doc, manifest, sub)

    for lcls in ("short", "medium", "long"):
        sub = [d for d in all_ids if manifest[d]["length_class"] == lcls]
        out["by_length_class"][lcls] = evaluate_predictions(preds_by_doc, manifest, sub)

    for dist in ("near", "far"):
        sub = [d for d in all_ids if manifest[d].get("distance") == dist]
        if sub:
            out["by_distance"][dist] = evaluate_predictions(preds_by_doc, manifest, sub)

    return out
