"""Automated Fold 1 vs Fold 2 diagnostic and passage-level audit."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.localization.data import PilotData, ROOT, load_all_models, load_pilot_data
from src.localization.detectors import decode_first_alarm, decode_step_mle
from src.localization.metrics import evaluate_chunk_level, evaluate_predictions

DIAG_DIR = ROOT / "results" / "diagnostics"


def _classify_wrong_location(
    flagged_chunks: list[int],
    gold: int,
    n_chunks: int,
) -> str:
    """Categorize a wrong-location first alarm into spike, cluster, or miss."""
    assert flagged_chunks
    first = flagged_chunks[0]
    if first > gold + 1:
        return "late_detection"
    has_onset_window = any(abs(c - gold) <= 1 for c in flagged_chunks)
    if not has_onset_window:
        return "pre_onset_only_no_onset_hit"
    # Check whether the early alarm at `first` is isolated (not sustained >=3 chunks)
    run_len = 1
    while (first + run_len) in flagged_chunks:
        run_len += 1
    if run_len == 1:
        return "isolated_early_spike_with_onset_hit"
    return "early_cluster_with_onset_hit"


def run_fold_audit(pilot: PilotData, models: dict[str, dict[tuple[str, int], dict[str, Any]]]) -> dict[str, Any]:
    """Produce quantitative Fold 1 vs Fold 2 audit and passage-level case studies."""
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    f1_test = set(pilot.folds["fold_1"]["test_ids"])

    # 1. Structural fold comparison
    structural: dict[str, Any] = {}
    for fold_name in ("fold_1", "fold_2"):
        ids = sorted(pilot.folds[fold_name]["test_ids"])
        drift_ids = [d for d in ids if pilot.manifest[d]["drift"]]
        lengths = Counter(pilot.manifest[d]["length_class"] for d in drift_ids)
        distances = Counter(pilot.manifest[d].get("distance", "n/a") for d in drift_ids)
        base_titles = Counter(pilot.manifest[d]["base"]["title"] for d in drift_ids)
        total_eligible = sum(pilot.manifest[d]["n_chunks"] - 3 for d in ids)
        pre_onset_chunks = sum(
            (pilot.manifest[d]["onset"]["chunk"] - 3)
            if pilot.manifest[d]["drift"]
            else (pilot.manifest[d]["n_chunks"] - 3)
            for d in ids
        )
        structural[fold_name] = {
            "n_docs": len(ids),
            "n_drift": len(drift_ids),
            "drift_length_counts": dict(lengths),
            "drift_distance_counts": dict(distances),
            "drift_base_titles": dict(base_titles),
            "total_eligible_chunks": total_eligible,
            "non_drift_eligible_chunks": pre_onset_chunks,
        }

    # 2. Chunk-level vs first-alarm vs step_mle across Qwen & Phi models
    ft_names = [
        "qwen_base", "qwen_r4", "qwen_r8", "qwen_r16", "qwen_ada",
        "phi_r4", "phi_r8", "phi_r16", "phi_ada",
    ]
    comparison_rows: list[dict[str, Any]] = []
    for name in ft_names:
        recs = models[name]
        for split_label, split_ids in [
            ("pooled", sorted(pilot.manifest)),
            ("fold_1", sorted(pilot.folds["fold_1"]["test_ids"])),
            ("fold_2", sorted(pilot.folds["fold_2"]["test_ids"])),
        ]:
            first_preds = {
                d: decode_first_alarm(
                    [recs[(d, c)]["drift"] for c in range(3, pilot.manifest[d]["n_chunks"])]
                )[0]
                for d in split_ids
            }
            step_preds = {
                d: decode_step_mle(
                    [recs[(d, c)]["drift"] for c in range(3, pilot.manifest[d]["n_chunks"])]
                )[0]
                for d in split_ids
            }
            ev_first = evaluate_predictions(first_preds, pilot.manifest, split_ids)
            ev_step = evaluate_predictions(step_preds, pilot.manifest, split_ids)
            ck = evaluate_chunk_level(recs, pilot.manifest, split_ids)
            comparison_rows.append(
                {
                    "model": name,
                    "split": split_label,
                    "first_loc_pm1": ev_first["localized_pm1"],
                    "first_loc_post01": ev_first["localized_post01"],
                    "first_clean_fa": ev_first["clean_false_alarm"],
                    "first_success": round(ev_first["overall_success"], 4),
                    "step_loc_pm1": ev_step["localized_pm1"],
                    "step_clean_fa": ev_step["clean_false_alarm"],
                    "step_success": round(ev_step["overall_success"], 4),
                    "chunk_f1": round(ck["chunk_f1"], 4),
                    "pre_fp_rate": round(ck["pre_fp_rate"], 4),
                    "clean_fp_rate": round(ck["clean_fp_rate"], 4),
                    "post_recall": round(ck["post_recall"], 4),
                    "onset_window_hits": ck["onset_window_hits"],
                    "n_drift": ck["n_drift"],
                }
            )

    csv_path = DIAG_DIR / "chunk_vs_first_alarm.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    # 3. Tolerance-mirage audit on TCP chunk 47 & Computer security 44-45 + wrong-location breakdown
    tcp_long_docs = ["doc_0005", "doc_0011", "doc_0017", "doc_0023"]
    sec_long_docs = ["doc_0006", "doc_0012", "doc_0018", "doc_0024"]
    tcp_audit = {}
    for did in tcp_long_docs:
        gold = pilot.manifest[did]["onset"]["chunk"]
        tcp_audit[did] = {
            "gold": gold,
            "models": {
                m: {
                    "flagged_46_50": [c for c in range(46, 51) if models[m][(did, c)]["drift"] == 1],
                    "post_onset_flagged": sum(
                        models[m][(did, c)]["drift"]
                        for c in range(gold, pilot.manifest[did]["n_chunks"])
                    ),
                    "post_onset_total": pilot.manifest[did]["n_chunks"] - gold,
                    "first_alarm": decode_first_alarm(
                        [models[m][(did, c)]["drift"] for c in range(3, pilot.manifest[did]["n_chunks"])]
                    )[0],
                }
                for m in ("qwen_base", "qwen_r16", "phi_r16", "phi_ada")
            },
        }

    wrong_location_taxonomy: dict[str, Any] = {}
    for m in ("qwen_base", "qwen_r16", "phi_r16", "phi_ada"):
        cats: Counter[str] = Counter()
        by_doc: dict[str, Any] = {}
        for did in sorted(pilot.manifest):
            meta = pilot.manifest[did]
            if not meta["drift"]:
                continue
            gold = meta["onset"]["chunk"]
            flagged = [c for c in range(3, meta["n_chunks"]) if models[m][(did, c)]["drift"] == 1]
            if not flagged:
                continue
            first = flagged[0]
            if abs(first - gold) > 1:
                cat = _classify_wrong_location(flagged, gold, meta["n_chunks"])
                cats[cat] += 1
                by_doc[did] = {
                    "fold": "fold_1" if did in f1_test else "fold_2",
                    "gold": gold,
                    "first_alarm": first,
                    "category": cat,
                }
        wrong_location_taxonomy[m] = {"counts": dict(cats), "documents": by_doc}

    audit = {
        "structural_fold_asymmetry": structural,
        "chunk_vs_first_alarm": comparison_rows,
        "tcp_chunk47_tolerance_audit": tcp_audit,
        "wrong_location_taxonomy": wrong_location_taxonomy,
    }
    (DIAG_DIR / "fold_disparity_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # 4. Passage-level audit markdown
    case_specs = [
        ("Computer security long docs (Fold 2)", "doc_0012", [0, 3, 5, 39, 44, 45, 47, 48]),
        ("Computer security abrupt (Fold 2)", "doc_0006", [0, 3, 44, 72, 73, 74]),
        ("TCP long entity/stance (Fold 1)", "doc_0017", [0, 46, 47, 48, 49]),
        ("Virtual memory near-abrupt (Fold 2)", "doc_0003", [0, 5, 6, 7, 15]),
        ("DNS medium abrupt/entity (Fold 1)", "doc_0004", [0, 5, 25, 30]),
        ("B-tree medium stance (Fold 2)", "doc_0022", [0, 21, 24, 25, 27]),
        ("Distributed consensus clean (Fold 2)", "doc_0029", [0, 6, 15, 43, 48]),
    ]
    md_lines = [
        "# Passage-Level Diagnostic Audit (Fold 1 vs Fold 2 & Early Alarms)",
        "",
        "Excerpts taken verbatim from `data/docs/*.txt` (0-based 150-word chunks).",
        "",
    ]
    for title, did, indices in case_specs:
        meta = pilot.manifest[did]
        gold = meta["onset"]["chunk"] if meta["drift"] else None
        md_lines.append(f"## {title} — `{did}` ({meta['drift_type']}, gold={gold})")
        md_lines.append("")
        for idx in indices:
            if idx >= len(pilot.chunks[did]):
                continue
            flags = [
                m
                for m in ("qwen_base", "qwen_r16", "phi_r16", "phi_ada")
                if idx >= 3 and models[m][(did, idx)]["drift"] == 1
            ]
            tag = ", ".join(flags) if flags else "none"
            excerpt = pilot.chunks[did][idx][:420].replace("\n", " ")
            md_lines.append(f"- **Chunk {idx}** (flagged by: `{tag}`): {excerpt}...")
        md_lines.append("")

    (DIAG_DIR / "passage_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    return audit


if __name__ == "__main__":
    p = load_pilot_data()
    m = load_all_models(p)
    res = run_fold_audit(p, m)
    print("Saved fold audit to", DIAG_DIR)
    print("Structural:", json.dumps(res["structural_fold_asymmetry"], indent=2))
