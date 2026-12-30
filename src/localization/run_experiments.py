"""Leakage-free out-of-fold experiments for sequence decoders, ensembles, and hybrid filters."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.localization.data import PilotData, ROOT, load_all_models, load_pilot_data
from src.localization.detectors import (
    bernoulli_llrs,
    decode_confirm_2,
    decode_confirm_2_tail,
    decode_first_alarm,
    decode_llr_step,
    decode_step_mle,
    refine_boundary_local,
)
from src.localization.features import POSITION_FREE_FEATURES, extract_all_features
from src.localization.metrics import evaluate_by_subgroups, evaluate_predictions

LOC_DIR = ROOT / "results" / "localization"


def _doc_binary_seq(recs: dict[tuple[str, int], dict[str, Any]], doc_id: str, n_chunks: int) -> list[int]:
    return [int(recs[(doc_id, c)]["drift"]) for c in range(3, n_chunks)]


def _eval_variant(
    name: str,
    group: str,
    preds_by_doc: dict[str, int | None],
    doc_scores: dict[str, float],
    pilot: PilotData,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    overall = evaluate_predictions(preds_by_doc, pilot.manifest, doc_scores=doc_scores)
    subgroups = evaluate_by_subgroups(preds_by_doc, pilot.manifest, pilot.folds, doc_scores=doc_scores)
    return {
        "name": name,
        "group": group,
        "overall": overall,
        "subgroups": subgroups,
        "predictions": {
            d: {
                "gold": pilot.manifest[d]["onset"]["chunk"] if pilot.manifest[d]["drift"] else None,
                "pred": preds_by_doc[d],
                "score": round(float(doc_scores[d]), 4),
                "drift_type": pilot.manifest[d]["drift_type"],
                "length_class": pilot.manifest[d]["length_class"],
            }
            for d in sorted(pilot.manifest)
        },
        "extra": extra or {},
    }


def _run_oof_bernoulli_llr(
    model_name: str,
    recs: dict[tuple[str, int], dict[str, Any]],
    pilot: PilotData,
    penalty_mult: float,
) -> tuple[dict[str, int | None], dict[str, float]]:
    preds: dict[str, int | None] = {}
    scores: dict[str, float] = {}
    for split in pilot.folds.values():
        pre_n = pre_1 = post_n = post_1 = 0
        for did in split["train_ids"]:
            meta = pilot.manifest[did]
            gold = meta["onset"]["chunk"] if meta["drift"] else None
            for c in range(3, meta["n_chunks"]):
                y = recs[(did, c)]["drift"]
                if gold is not None and c >= gold:
                    post_n += 1
                    post_1 += y
                else:
                    pre_n += 1
                    pre_1 += y
        alpha = (pre_1 + 1.0) / (pre_n + 2.0)
        beta = (post_1 + 1.0) / (post_n + 2.0)

        for did in split["test_ids"]:
            seq = _doc_binary_seq(recs, did, pilot.manifest[did]["n_chunks"])
            llrs = bernoulli_llrs(seq, alpha=alpha, beta=beta)
            pen = penalty_mult * math.log(max(2, len(seq)))
            pred, score = decode_llr_step(llrs, penalty=pen)
            preds[did] = pred
            scores[did] = score
    return preds, scores


def run_exp_a_decoders(
    pilot: PilotData,
    models: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compare first_alarm, confirm_2, confirm_2_tail, step_mle, and OOF Bernoulli LLR across all 14 models."""
    results: list[dict[str, Any]] = []
    for mname, recs in models.items():
        for dec_name, fn in [
            ("first_alarm", decode_first_alarm),
            ("confirm_2", decode_confirm_2),
            ("confirm_2_tail", decode_confirm_2_tail),
            ("step_mle", decode_step_mle),
        ]:
            preds: dict[str, int | None] = {}
            scores: dict[str, float] = {}
            for did in sorted(pilot.manifest):
                seq = _doc_binary_seq(recs, did, pilot.manifest[did]["n_chunks"])
                p, s = fn(seq)
                preds[did] = p
                scores[did] = s
            results.append(_eval_variant(f"{mname} | {dec_name}", "ExpA_Decoder", preds, scores, pilot))

        for pm in (0.5, 1.0):
            preds, scores = _run_oof_bernoulli_llr(mname, recs, pilot, penalty_mult=pm)
            results.append(_eval_variant(f"{mname} | oof_llr_{pm}logL", "ExpA_Decoder", preds, scores, pilot))
    return results


def _run_oof_calibrated_ensemble(
    label: str,
    model_names: list[str],
    models: dict[str, dict[tuple[str, int], dict[str, Any]]],
    pilot: PilotData,
    penalty_mult: float = 0.5,
) -> dict[str, Any]:
    preds: dict[str, int | None] = {}
    scores: dict[str, float] = {}
    for split in pilot.folds.values():
        X_tr, y_tr = [], []
        for did in split["train_ids"]:
            meta = pilot.manifest[did]
            gold = meta["onset"]["chunk"] if meta["drift"] else None
            for c in range(3, meta["n_chunks"]):
                X_tr.append([models[m][(did, c)]["drift"] for m in model_names])
                y_tr.append(1 if (gold is not None and c >= gold) else 0)
        clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)
        clf.fit(X_tr, y_tr)

        for did in split["test_ids"]:
            nc = pilot.manifest[did]["n_chunks"]
            X_te = [[models[m][(did, c)]["drift"] for m in model_names] for c in range(3, nc)]
            probs = clf.predict_proba(X_te)[:, 1]
            llrs = [math.log(max(p, 1e-6) / max(1.0 - p, 1e-6)) for p in probs]
            pen = penalty_mult * math.log(max(2, len(llrs)))
            pred, score = decode_llr_step(llrs, penalty=pen)
            preds[did] = pred
            scores[did] = score
    return _eval_variant(label, "ExpB_Ensemble", preds, scores, pilot)


def run_exp_b_ensembles(
    pilot: PilotData,
    models: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Evaluate zero-shot and fine-tuned multi-model ensembles with step decoding."""
    results: list[dict[str, Any]] = []
    zs5 = ["zs_gemma", "zs_qwen", "zs_phi", "zs_mistral", "zs_nemotron"]

    # Zero-shot 5-model majority vote first_alarm vs step_mle
    for dec_name, fn, thr in [
        ("zs5_majority | first_alarm", decode_first_alarm, 0.5),
        ("zs5_majority | step_mle(t=0.5)", decode_step_mle, 0.5),
        ("zs5_soft_avg | step_mle(t=0.4)", decode_step_mle, 0.4),
    ]:
        preds, scores = {}, {}
        for did in sorted(pilot.manifest):
            nc = pilot.manifest[did]["n_chunks"]
            avg_seq = [sum(models[m][(did, c)]["drift"] for m in zs5) / 5.0 for c in range(3, nc)]
            p, s = fn(avg_seq, threshold=thr)
            preds[did] = p
            scores[did] = s
        results.append(_eval_variant(dec_name, "ExpB_Ensemble", preds, scores, pilot))

    # Fine-tuned soft-average & consensus boundary refinement
    for thr in (0.45, 0.5):
        preds, scores = {}, {}
        for did in sorted(pilot.manifest):
            nc = pilot.manifest[did]["n_chunks"]
            avg_seq = [0.5 * (models["qwen_r16"][(did, c)]["drift"] + models["phi_r16"][(did, c)]["drift"]) for c in range(3, nc)]
            p, s = decode_step_mle(avg_seq, threshold=thr, min_gain=0.5)
            preds[did] = p
            scores[did] = s
        results.append(_eval_variant(f"ft_q16_p16_avg | step_mle(t={thr})", "ExpB_Ensemble", preds, scores, pilot))

    # Out-of-fold calibrated logistic LLR ensembles
    for label, mlist, pm in [
        ("oof_cal_ens(zs5) | 0.5logL", zs5, 0.5),
        ("oof_cal_ens(q16,p16) | 0.5logL", ["qwen_r16", "phi_r16"], 0.5),
        ("oof_cal_ens(q16,p16,zs_nem) | 0.5logL", ["qwen_r16", "phi_r16", "zs_nemotron"], 0.5),
        ("oof_cal_ens(q16,p16,zs_nem,zs_gem) | 0.5logL", ["qwen_r16", "phi_r16", "zs_nemotron", "zs_gemma"], 0.5),
    ]:
        results.append(_run_oof_calibrated_ensemble(label, mlist, models, pilot, penalty_mult=pm))

    return results


def _feat_matrix(
    feat_data: dict[str, Any],
    doc_ids: list[str],
    manifest: dict[str, dict[str, Any]],
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]]]:
    X_rows, y_rows, keys = [], [], []
    for did in doc_ids:
        meta = manifest[did]
        gold = meta["onset"]["chunk"] if meta["drift"] else None
        doc_feats = feat_data["documents"][did]
        for c in range(3, meta["n_chunks"]):
            row = doc_feats[c]
            X_rows.append([float(row[f]) for f in feature_names])
            y_rows.append(1 if (gold is not None and c >= gold) else 0)
            keys.append((did, c))
    return np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int64), keys


def run_exp_c_cheap_and_hybrid(
    pilot: PilotData,
    models: dict[str, dict[tuple[str, int], dict[str, Any]]],
    feat_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Train OOF Learned Cheap Filters (position-free) and simulate 2-stage Hybrid pipelines."""
    results: list[dict[str, Any]] = []
    fnames = POSITION_FREE_FEATURES

    for clf_name, make_clf in [
        ("cheap_logreg", lambda: LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000)),
        ("cheap_hgb", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, min_samples_leaf=15, class_weight="balanced", random_state=42)),
    ]:
        oof_probs: dict[tuple[str, int], float] = {}
        oof_thresholds: dict[str, float] = {}

        for fold_name, split in pilot.folds.items():
            X_tr, y_tr, _ = _feat_matrix(feat_data, split["train_ids"], pilot.manifest, fnames)
            X_te, _, te_keys = _feat_matrix(feat_data, split["test_ids"], pilot.manifest, fnames)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)
            clf = make_clf()
            clf.fit(X_tr_s, y_tr)
            tr_probs = clf.predict_proba(X_tr_s)[:, 1]
            te_probs = clf.predict_proba(X_te_s)[:, 1]
            for k, p in zip(te_keys, te_probs):
                oof_probs[k] = float(p)
            # Tune high-recall candidate threshold strictly on train post-onset chunks (>= 90% recall)
            pos_probs = np.sort(tr_probs[y_tr == 1])
            idx_q = max(0, int(math.floor(0.10 * len(pos_probs))) - 1)
            oof_thresholds[fold_name] = float(min(0.45, pos_probs[idx_q]))

        # 1. Standalone cheap filter + LLR step decoder
        preds_sa, scores_sa = {}, {}
        for did in sorted(pilot.manifest):
            nc = pilot.manifest[did]["n_chunks"]
            llrs = [math.log(max(oof_probs[(did, c)], 1e-6) / max(1.0 - oof_probs[(did, c)], 1e-6)) for c in range(3, nc)]
            p, s = decode_llr_step(llrs, penalty=0.5 * math.log(max(2, len(llrs))))
            preds_sa[did] = p
            scores_sa[did] = s
        results.append(_eval_variant(f"{clf_name}_standalone | oof_llr", "ExpC_CheapFilter", preds_sa, scores_sa, pilot))

        # 2. Hybrid 2-stage: cheap filter flags candidate chunks (+-1 neighborhood) -> LLM verifies selected chunks
        for llm_name in ("qwen_r16", "phi_r16"):
            preds_hy, scores_hy = {}, {}
            total_calls = 0
            for fold_name, split in pilot.folds.items():
                thr = oof_thresholds[fold_name]
                for did in split["test_ids"]:
                    nc = pilot.manifest[did]["n_chunks"]
                    cand = {c for c in range(3, nc) if oof_probs[(did, c)] >= thr}
                    # Expand by +-1 chunk for local transition confirmation
                    queried = {
                        nb
                        for c in cand
                        for nb in (c - 1, c, c + 1)
                        if 3 <= nb < nc
                    }
                    total_calls += len(queried)
                    seq = [models[llm_name][(did, c)]["drift"] if c in queried else 0 for c in range(3, nc)]
                    p, s = decode_step_mle(seq)
                    preds_hy[did] = p
                    scores_hy[did] = s
            saved_pct = 1.0 - (total_calls / 913.0)
            results.append(
                _eval_variant(
                    f"hybrid({clf_name} -> {llm_name}) | step_mle",
                    "ExpC_Hybrid",
                    preds_hy,
                    scores_hy,
                    pilot,
                    extra={"llm_calls": total_calls, "total_eligible": 913, "calls_saved_pct": round(saved_pct, 4)},
                )
            )
    return results


def run_exp_d_fusion_and_refinement(
    pilot: PilotData,
    models: dict[str, dict[tuple[str, int], dict[str, Any]]],
    feat_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Test OOF cheap-feature + LLM fusion and local boundary refinement around step_mle."""
    results: list[dict[str, Any]] = []
    fnames = POSITION_FREE_FEATURES

    # D1: OOF logistic fusion of LLM predictions + position-free cheap features
    for label, llm_cols in [
        ("fusion(q16 + cheap) | oof_llr", ["qwen_r16"]),
        ("fusion(q16 + p16 + cheap) | oof_llr", ["qwen_r16", "phi_r16"]),
    ]:
        preds, scores = {}, {}
        for split in pilot.folds.values():
            X_tr_f, y_tr, tr_keys = _feat_matrix(feat_data, split["train_ids"], pilot.manifest, fnames)
            X_te_f, _, te_keys = _feat_matrix(feat_data, split["test_ids"], pilot.manifest, fnames)
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr_f)
            X_te_s = scaler.transform(X_te_f)

            X_tr_llm = np.asarray([[models[m][k]["drift"] for m in llm_cols] for k in tr_keys], dtype=np.float64)
            X_te_llm = np.asarray([[models[m][k]["drift"] for m in llm_cols] for k in te_keys], dtype=np.float64)

            X_tr_all = np.hstack([X_tr_llm, X_tr_s])
            X_te_all = np.hstack([X_te_llm, X_te_s])

            clf = LogisticRegression(class_weight="balanced", C=0.25, max_iter=1000)
            clf.fit(X_tr_all, y_tr)
            probs = clf.predict_proba(X_te_all)[:, 1]
            prob_map = {k: float(p) for k, p in zip(te_keys, probs)}

            for did in split["test_ids"]:
                nc = pilot.manifest[did]["n_chunks"]
                llrs = [math.log(max(prob_map[(did, c)], 1e-6) / max(1.0 - prob_map[(did, c)], 1e-6)) for c in range(3, nc)]
                p, s = decode_llr_step(llrs, penalty=0.5 * math.log(max(2, len(llrs))))
                preds[did] = p
                scores[did] = s
        results.append(_eval_variant(label, "ExpD_Fusion", preds, scores, pilot))

    # D2: Local boundary refinement around qwen_r16 step_mle (zero-parameter local contrast & OOF transition scorer)
    # Zero-parameter local drop score: higher when chunk c drops sharply from c-1 or flips stance relative to prev
    preds_ref_z, scores_ref_z = {}, {}
    for did in sorted(pilot.manifest):
        nc = pilot.manifest[did]["n_chunks"]
        seq = _doc_binary_seq(models["qwen_r16"], did, nc)
        coarse, doc_score = decode_step_mle(seq)
        doc_feats = feat_data["documents"][did]
        # Only consider chunks inside [coarse-3, coarse+3] that either qwen_r16 or phi_r16 flagged or have strong local cliff
        b_scores: dict[int, float] = {}
        for c in range(3, nc):
            f = doc_feats[c]
            # Local cliff + dual-model agreement at onset c (transition from c-1=0 to c=1)
            q_trans = 1.0 if (models["qwen_r16"][(did, c)]["drift"] == 1 and (c == 3 or models["qwen_r16"][(did, c - 1)]["drift"] == 0)) else 0.0
            p_trans = 1.0 if (models["phi_r16"][(did, c)]["drift"] == 1 and (c == 3 or models["phi_r16"][(did, c - 1)]["drift"] == 0)) else 0.0
            local_cliff = max(0.0, -f["local_min_adj_drop"]) + max(0.0, -f["moving_anchor_delta"]) + max(0.0, f["stance_shift_prev"]) * 10.0
            b_scores[c] = 0.6 * q_trans + 0.5 * p_trans + 1.5 * local_cliff
        refined = refine_boundary_local(coarse, b_scores, nc, window=3, min_improvement=0.15)
        preds_ref_z[did] = refined
        scores_ref_z[did] = doc_score
    results.append(_eval_variant("refine_local(q16_step + p16 + cliff)", "ExpD_Refine", preds_ref_z, scores_ref_z, pilot))

    # D3: OOF boundary transition classifier around coarse qwen_r16 step_mle
    preds_ref_oof, scores_ref_oof = {}, {}
    for split in pilot.folds.values():
        X_b_tr, y_b_tr = [], []
        for did in split["train_ids"]:
            meta = pilot.manifest[did]
            gold = meta["onset"]["chunk"] if meta["drift"] else None
            doc_feats = feat_data["documents"][did]
            for c in range(3, meta["n_chunks"]):
                f = doc_feats[c]
                X_b_tr.append([
                    models["qwen_r16"][(did, c)]["drift"],
                    models["phi_r16"][(did, c)]["drift"],
                    f["adjacent_sim"],
                    f["moving_anchor_sim"],
                    f["local_min_adj_drop"],
                    f["stance_shift_prev"],
                    f["ner_jaccard_adj"],
                ])
                y_b_tr.append(1 if (gold is not None and abs(c - gold) <= 0) else 0)
        scaler = StandardScaler()
        Xb_s = scaler.fit_transform(X_b_tr)
        b_clf = LogisticRegression(class_weight="balanced", C=0.5, max_iter=1000)
        b_clf.fit(Xb_s, y_b_tr)

        for did in split["test_ids"]:
            nc = pilot.manifest[did]["n_chunks"]
            seq = _doc_binary_seq(models["qwen_r16"], did, nc)
            coarse, doc_score = decode_step_mle(seq)
            if coarse is None:
                preds_ref_oof[did] = None
                scores_ref_oof[did] = doc_score
                continue
            doc_feats = feat_data["documents"][did]
            b_scores = {}
            for c in range(3, nc):
                f = doc_feats[c]
                x = scaler.transform([[
                    models["qwen_r16"][(did, c)]["drift"],
                    models["phi_r16"][(did, c)]["drift"],
                    f["adjacent_sim"],
                    f["moving_anchor_sim"],
                    f["local_min_adj_drop"],
                    f["stance_shift_prev"],
                    f["ner_jaccard_adj"],
                ]])
                b_scores[c] = float(b_clf.predict_proba(x)[0, 1])
            preds_ref_oof[did] = refine_boundary_local(coarse, b_scores, nc, window=2, min_improvement=0.10)
            scores_ref_oof[did] = doc_score
    results.append(_eval_variant("refine_oof(q16_step + b_clf w=2)", "ExpD_Refine", preds_ref_oof, scores_ref_oof, pilot))

    return results


def run_all_experiments() -> dict[str, Any]:
    """Run Exp A-D, save JSON and CSV summaries under results/localization/."""
    LOC_DIR.mkdir(parents=True, exist_ok=True)
    pilot = load_pilot_data()
    models = load_all_models(pilot)
    feat_data = extract_all_features(pilot, force=False)

    all_variants: list[dict[str, Any]] = []
    all_variants.extend(run_exp_a_decoders(pilot, models))
    all_variants.extend(run_exp_b_ensembles(pilot, models))
    all_variants.extend(run_exp_c_cheap_and_hybrid(pilot, models, feat_data))
    all_variants.extend(run_exp_d_fusion_and_refinement(pilot, models, feat_data))

    summary_rows: list[dict[str, Any]] = []
    for v in all_variants:
        ov = v["overall"]
        f1 = v["subgroups"]["by_fold"]["fold_1"]
        f2 = v["subgroups"]["by_fold"]["fold_2"]
        summary_rows.append(
            {
                "name": v["name"],
                "group": v["group"],
                "loc_pm1": ov["localized_pm1"],
                "loc_pm2": ov["localized_pm2"],
                "loc_pm3": ov["localized_pm3"],
                "loc_post01": ov["localized_post01"],
                "wrong_location": ov["wrong_location"],
                "no_alarm": ov["no_alarm"],
                "clean_fa": ov["clean_false_alarm"],
                "overall_success": round(ov["overall_success"], 4),
                "document_f1": round(ov["document_f1"] or 0.0, 4),
                "f1_loc": f1["localized_pm1"],
                "f2_loc": f2["localized_pm1"],
                "mae": round(ov["mae"], 3) if ov["mae"] is not None else None,
                "mean_delay": round(ov["mean_delay"], 3) if ov["mean_delay"] is not None else None,
                "mean_pk": round(ov["mean_pk"], 4),
                "mean_wd": round(ov["mean_windowdiff"], 4),
                "auroc": round(ov["auroc"], 4) if ov["auroc"] is not None else None,
                "llm_calls": v["extra"].get("llm_calls", 913 if "cheap_" not in v["name"] else 0),
                "calls_saved_pct": v["extra"].get("calls_saved_pct", 0.0 if "cheap_" not in v["name"] else 1.0),
            }
        )

    csv_path = LOC_DIR / "summary_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save compact per-document predictions for key variants
    key_names = {
        "qwen_base | first_alarm",
        "qwen_r16 | first_alarm",
        "qwen_r16 | step_mle",
        "phi_r16 | first_alarm",
        "phi_r16 | step_mle",
        "phi_ada | first_alarm",
        "zs_qwen | step_mle",
        "zs_nemotron | step_mle",
        "zs5_soft_avg | step_mle(t=0.4)",
        "hybrid(cheap_logreg -> qwen_r16) | step_mle",
        "fusion(q16 + cheap) | oof_llr",
    }
    per_doc_rows: list[dict[str, Any]] = []
    for v in all_variants:
        if v["name"] in key_names:
            for did, pinfo in v["predictions"].items():
                per_doc_rows.append({"variant": v["name"], "doc_id": did, **pinfo})

    with (LOC_DIR / "per_document_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["variant", "doc_id", "gold", "pred", "score", "drift_type", "length_class"])
        writer.writeheader()
        writer.writerows(per_doc_rows)

    (LOC_DIR / "experiment_results.json").write_text(
        json.dumps({"summary": summary_rows, "variants": all_variants}, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {"summary": summary_rows, "variants": all_variants}


if __name__ == "__main__":
    out = run_all_experiments()
    print(f"Completed {len(out['summary'])} experimental variants. Saved to {LOC_DIR}")
