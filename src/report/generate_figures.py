"""Generate publication-quality vector figures for final_report.tex.

Reads exclusively from verified project artifacts under data/ and results/
without modifying any existing files. Saves vector PDFs to figures/ and
180-DPI PNG previews to tmp/fig_previews/.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.localization.data import load_all_models, load_pilot_data
from src.localization.detectors import decode_step_mle
from src.localization.features import POSITION_FREE_FEATURES

FIG_DIR = ROOT / "figures"
PREVIEW_DIR = ROOT / "tmp" / "fig_previews"

# Consistent colorblind-safe palette
NAVY = "#1B4F72"
STEEL = "#2E86C1"
TEAL = "#148F77"
AMBER = "#D35400"
CRIMSON = "#B03A2E"
SLATE = "#6C7A89"
PURPLE = "#6C3483"
LIGHT_GRAY = "#E5E7EB"
DARK_TEXT = "#1F2937"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _load_summary_map() -> dict[str, dict[str, str]]:
    path = ROOT / "results" / "localization" / "summary_table.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return {row["name"]: row for row in csv.DictReader(f)}


def _load_chunk_vs_first_map() -> dict[tuple[str, str], dict[str, str]]:
    path = ROOT / "results" / "diagnostics" / "chunk_vs_first_alarm.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return {(row["model"], row["split"]): row for row in csv.DictReader(f)}


def _load_experiment_variants() -> dict[str, dict]:
    path = ROOT / "results" / "localization" / "experiment_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {v["name"]: v for v in data["variants"]}


def _compute_cusum_subgroups() -> dict[str, tuple[int, int]]:
    ab_path = ROOT / "results" / "baselines" / "additional_baselines_20261103T141843Z_c8d1dce9.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    preds = {r["doc_id"]: r["guess"] for r in ab["methods"]["cusum"]["predictions"]}
    manifest = {
        json.loads(line)["doc_id"]: json.loads(line)
        for line in (ROOT / "data" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    out: dict[str, tuple[int, int]] = {}
    for dt in ("abrupt", "gradual", "entity", "stance"):
        docs = [d for d, m in manifest.items() if m["drift"] and m["drift_type"] == dt]
        hits = sum(1 for d in docs if preds[d] is not None and abs(preds[d] - manifest[d]["onset"]["chunk"]) <= 1)
        out[dt] = (hits, len(docs))
    for lc in ("short", "medium", "long"):
        docs = [d for d, m in manifest.items() if m["drift"] and m["length_class"] == lc]
        hits = sum(1 for d in docs if preds[d] is not None and abs(preds[d] - manifest[d]["onset"]["chunk"]) <= 1)
        out[lc] = (hits, len(docs))
    clean_docs = [d for d, m in manifest.items() if not m["drift"]]
    out["clean"] = (sum(1 for d in clean_docs if preds[d] is None), len(clean_docs))
    return out


def _get_hgb_queried_chunks(pilot) -> dict[str, set[int]]:
    feat_data = json.loads((ROOT / "results" / "localization" / "cheap_features.json").read_text(encoding="utf-8"))
    fnames = POSITION_FREE_FEATURES

    def _mat(doc_ids):
        X, y, keys = [], [], []
        for did in doc_ids:
            meta = pilot.manifest[did]
            gold = meta["onset"]["chunk"] if meta["drift"] else None
            df = feat_data["documents"][did]
            for c in range(3, meta["n_chunks"]):
                X.append([float(df[c][fn]) for fn in fnames])
                y.append(1 if (gold is not None and c >= gold) else 0)
                keys.append((did, c))
        return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64), keys

    queried_by_doc: dict[str, set[int]] = {}
    for split in pilot.folds.values():
        X_tr, y_tr, _ = _mat(split["train_ids"])
        X_te, _, te_keys = _mat(split["test_ids"])
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=80,
            learning_rate=0.05,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(X_tr_s, y_tr)
        tr_probs = clf.predict_proba(X_tr_s)[:, 1]
        te_probs = clf.predict_proba(X_te_s)[:, 1]
        pos_probs = np.sort(tr_probs[y_tr == 1])
        idx_q = max(0, int(math.floor(0.10 * len(pos_probs))) - 1)
        thr = float(min(0.45, pos_probs[idx_q]))
        prob_map = {k: float(p) for k, p in zip(te_keys, te_probs)}
        for did in split["test_ids"]:
            nc = pilot.manifest[did]["n_chunks"]
            cand = {c for c in range(3, nc) if prob_map[(did, c)] >= thr}
            queried_by_doc[did] = {
                nb for c in cand for nb in (c - 1, c, c + 1) if 3 <= nb < nc
            }
    return queried_by_doc


def make_fig1_progression(smap: dict[str, dict[str, str]]) -> None:
    """Overall success progression and localized vs. clean FA breakdown across Phases 1-4."""
    def _row_vals(key: str) -> tuple[float, int, int]:
        r = smap[key]
        return float(r["overall_success"]) * 100.0, int(r["loc_pm1"]), int(r["clean_fa"])

    entries = [
        # (Label, success%, loc/24, clean_fa/6, phase_color, phase_tag)
        ("TextTiling (1st boundary)", 0.0, 0, 6, SLATE, "Phase 1: Unsupervised"),
        ("Anchor similarity", 13.3, 1, 3, SLATE, "Phase 1: Unsupervised"),
        ("PELT (penalty = 0.01)", 26.7, 2, 0, SLATE, "Phase 1: Unsupervised"),
        ("CUSUM (adjacent sim.)", 33.3, 5, 1, SLATE, "Phase 1: Unsupervised"),
        ("Llama 3.1:8B (ZS)", 0.0, 0, 6, STEEL, "Phase 2: Zero-Shot LLM"),
        ("Phi-4 Mini (ZS)", 16.7, 4, 5, STEEL, "Phase 2: Zero-Shot LLM"),
        ("Gemma (ZS, Q8_0)", 23.3, 5, 4, STEEL, "Phase 2: Zero-Shot LLM"),
        ("Nemotron 3 Nano 4B (ZS)", 36.7, 7, 2, STEEL, "Phase 2: Zero-Shot LLM"),
        ("Qwen3:8B (ZS)", 46.7, 10, 2, STEEL, "Phase 2: Zero-Shot LLM"),
        ("ModernBERT (Full FT)", 20.0, 0, 0, PURPLE, "Phase 3: Fine-Tuning (first_alarm)"),
        ("Phi-4 LoRA r16 (first_alarm)", *_row_vals("phi_r16 | first_alarm"), PURPLE, "Phase 3: Fine-Tuning (first_alarm)"),
        ("Qwen3 LoRA r16 (first_alarm)", *_row_vals("qwen_r16 | first_alarm"), PURPLE, "Phase 3: Fine-Tuning (first_alarm)"),
        ("Phi-4 LoRA r16 + step_mle", *_row_vals("phi_r16 | step_mle"), TEAL, "Phase 4: Decoding & Hybrid (Wk 7)"),
        ("Qwen3 LoRA r16 + step_mle", *_row_vals("qwen_r16 | step_mle"), TEAL, "Phase 4: Decoding & Hybrid (Wk 7)"),
        ("refine_local (q16+p16+cliff)", *_row_vals("refine_local(q16_step + p16 + cliff)"), TEAL, "Phase 4: Decoding & Hybrid (Wk 7)"),
        ("hybrid (cheap_hgb→q16, -68%)", *_row_vals("hybrid(cheap_hgb -> qwen_r16) | step_mle"), NAVY, "Phase 4: Decoding & Hybrid (Wk 7)"),
    ]

    labels = [e[0] for e in entries]
    success = [e[1] for e in entries]
    locs = [e[2] for e in entries]
    fas = [e[3] for e in entries]
    colors = [e[4] for e in entries]
    y = np.arange(len(entries))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 4.9), sharey=True,
        gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.08},
    )

    bars = ax1.barh(y, success, color=colors, height=0.68, edgecolor="none", zorder=3)
    ax1.grid(axis="x", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Overall Success (% of 30 documents)")
    ax1.set_title("A. Overall Success Progression", loc="left", pad=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    for bar, s, loc, fa in zip(bars, success, locs, fas):
        ax1.text(
            s + 1.5, bar.get_y() + bar.get_height() / 2,
            f"{s:.1f}%", va="center", ha="left", fontsize=7.6, color=DARK_TEXT, fontweight="bold",
        )

    # Subtle horizontal phase separators
    for sep in (3.5, 8.5, 11.5):
        ax1.axhline(sep, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)
        ax2.axhline(sep, color="#CBD5E1", linestyle=":", linewidth=0.9, zorder=1)

    # Panel B: Drift Localized /24 (positive right) vs Clean False Alarms /6 (negative left)
    ax2.barh(y, locs, color=TEAL, height=0.58, alpha=0.9, label="Drift Localized (/24)", zorder=3)
    ax2.barh(y, [-fa * 2 for fa in fas], color=CRIMSON, height=0.58, alpha=0.88, label="Clean FA (/6, ×2 scale)", zorder=3)
    ax2.axvline(0, color="#334155", linewidth=0.9, zorder=4)
    ax2.grid(axis="x", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax2.set_xlim(-15, 25)
    ax2.set_xticks([-12, -6, 0, 8, 16, 24])
    ax2.set_xticklabels(["6", "3", "0", "8", "16", "24"])
    ax2.set_xlabel("Clean FA (/6)  ←  |  →  Localized (/24)")
    ax2.set_title("B. Hits vs. False Alarms", loc="left", pad=8)
    ax2.tick_params(axis="y", left=False)

    for yi, loc, fa in zip(y, locs, fas):
        if loc > 0:
            ax2.text(loc + 0.6, yi, f"{loc}", va="center", ha="left", fontsize=7.2, color=TEAL, fontweight="bold")
        if fa > 0:
            ax2.text(-fa * 2 - 0.6, yi, f"{fa}", va="center", ha="right", fontsize=7.2, color=CRIMSON, fontweight="bold")

    legend_handles = [
        mpatches.Patch(color=SLATE, label="Traditional (Wk 3–4)"),
        mpatches.Patch(color=STEEL, label="Zero-Shot LLM (Wk 4)"),
        mpatches.Patch(color=PURPLE, label="FT, first_alarm (Wk 5–6)"),
        mpatches.Patch(color=TEAL, label="Decoding / Refine (Wk 7)"),
        mpatches.Patch(color=NAVY, label="Hybrid -68% calls (Wk 7)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.52, -0.10), frameon=True, fontsize=7.5,
    )
    _save(fig, "fig1_progression")


def make_fig2_chunk_vs_first_alarm(cmap: dict[tuple[str, str], dict[str, str]]) -> None:
    """Chunk-level quality vs first_alarm distortion and step_mle recovery."""
    models = ["qwen_base", "qwen_r4", "qwen_r8", "qwen_r16", "qwen_ada",
              "phi_r4", "phi_r8", "phi_r16", "phi_ada"]
    labels = ["Qwen\nbase", "Qwen\nr4", "Qwen\nr8", "Qwen\nr16", "Qwen\nAda",
              "Phi\nr4", "Phi\nr8", "Phi\nr16", "Phi\nAda"]

    chunk_f1 = [float(cmap[(m, "pooled")]["chunk_f1"]) * 100.0 for m in models]
    post_rec = [float(cmap[(m, "pooled")]["post_recall"]) * 100.0 for m in models]
    pre_fp = [float(cmap[(m, "pooled")]["pre_fp_rate"]) * 100.0 for m in models]
    first_loc = [int(cmap[(m, "pooled")]["first_loc_pm1"]) for m in models]
    step_loc = [int(cmap[(m, "pooled")]["step_loc_pm1"]) for m in models]
    onset_hits = [int(cmap[(m, "pooled")]["onset_window_hits"]) for m in models]

    x = np.arange(len(models))
    w = 0.27

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.8, 5.2), sharex=True,
                                   gridspec_kw={"hspace": 0.24})

    # Panel A: Chunk-level metrics
    b1 = ax1.bar(x - w, chunk_f1, width=w, color=NAVY, label="Chunk F1 (%)", zorder=3)
    b2 = ax1.bar(x, post_rec, width=w, color=TEAL, label="Post-Onset Recall (%)", zorder=3)
    b3 = ax1.bar(x + w, pre_fp, width=w, color=CRIMSON, label="Pre-Onset FP Rate (%)", zorder=3)
    ax1.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax1.axvline(4.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Underlying Chunk-Level Performance (Pooled 913 Eligible Chunks)", loc="left", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.6, frameon=False)

    for bar, val in zip(b1, chunk_f1):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.4, color=NAVY, fontweight="bold")
    for bar, val in zip(b3, pre_fp):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.1, color=CRIMSON)

    # Panel B: Dumbbell chart showing first_alarm -> step_mle vs onset-window coverage
    ax2.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax2.axvline(4.5, color="#94A3B8", linestyle=":", linewidth=1.0)

    # Onset window hits reference markers
    ax2.scatter(x, onset_hits, marker="_", s=340, linewidths=2.4, color=SLATE,
                label="Onset-window hits (±1, /24)", zorder=3)

    for xi, f_l, s_l in zip(x, first_loc, step_loc):
        c_line = TEAL if s_l > f_l else (CRIMSON if s_l < f_l else SLATE)
        ax2.plot([xi, xi], [f_l, s_l], color=c_line, linewidth=2.6, zorder=4)
        # Small label for delta
        dy = 0.8 if s_l >= f_l else -0.9
        va = "bottom" if s_l >= f_l else "top"
        delta = s_l - f_l
        ax2.text(xi + 0.16, (f_l + s_l) / 2, f"{delta:+d}",
                 ha="left", va="center", fontsize=7.2, color=c_line, fontweight="bold")

    ax2.scatter(x, first_loc, s=62, color=AMBER, edgecolor="white", linewidth=0.8,
                label="first_alarm Loc (±1, /24)", zorder=5)
    ax2.scatter(x, step_loc, s=72, marker="D", color=NAVY, edgecolor="white", linewidth=0.8,
                label="step_mle Loc (±1, /24)", zorder=6)

    ax2.set_ylim(0.5, 24.5)
    ax2.set_yticks([4, 8, 12, 16, 20, 24])
    ax2.set_ylabel("Drift Docs (/24)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("B. Document Onset Localization: first_alarm vs. Zero-Parameter step_mle", loc="left", pad=7)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, fontsize=7.4)

    # Family annotations
    ax1.text(2.0, 106.5, "Qwen3-8B (NF4 QLoRA / AdaLoRA)", ha="center", va="top",
             fontsize=7.6, color="#475569", fontweight="bold")
    ax1.text(6.5, 106.5, "Phi-4-mini (NF4 QLoRA / AdaLoRA)", ha="center", va="top",
             fontsize=7.6, color="#475569", fontweight="bold")

    _save(fig, "fig2_chunk_vs_first_alarm")


def make_fig3_fold_disparity(
    cmap: dict[tuple[str, str], dict[str, str]],
    smap: dict[str, dict[str, str]],
    variants: dict[str, dict],
) -> None:
    """Fold 1 vs Fold 2 gap and symmetric +-1 vs strict [0,+1] TCP chunk-47 audit."""
    # Panel A: Fold 1 vs Fold 2 localized /12
    items = [
        ("Qwen\nbase\n(1st)", int(cmap[("qwen_base", "fold_1")]["first_loc_pm1"]),
         int(cmap[("qwen_base", "fold_2")]["first_loc_pm1"])),
        ("Qwen\nr16\n(1st)", int(cmap[("qwen_r16", "fold_1")]["first_loc_pm1"]),
         int(cmap[("qwen_r16", "fold_2")]["first_loc_pm1"])),
        ("Phi\nr16\n(1st)", int(cmap[("phi_r16", "fold_1")]["first_loc_pm1"]),
         int(cmap[("phi_r16", "fold_2")]["first_loc_pm1"])),
        ("Phi\nAda\n(1st)", int(cmap[("phi_ada", "fold_1")]["first_loc_pm1"]),
         int(cmap[("phi_ada", "fold_2")]["first_loc_pm1"])),
        ("Phi\nr16\n(step)", int(cmap[("phi_r16", "fold_1")]["step_loc_pm1"]),
         int(cmap[("phi_r16", "fold_2")]["step_loc_pm1"])),
        ("Qwen\nr16\n(step)", int(cmap[("qwen_r16", "fold_1")]["step_loc_pm1"]),
         int(cmap[("qwen_r16", "fold_2")]["step_loc_pm1"])),
        ("hybrid\nhgb→\nq16", int(smap["hybrid(cheap_hgb -> qwen_r16) | step_mle"]["f1_loc"]),
         int(smap["hybrid(cheap_hgb -> qwen_r16) | step_mle"]["f2_loc"])),
        ("refine\nlocal\n(q+p)", int(smap["refine_local(q16_step + p16 + cliff)"]["f1_loc"]),
         int(smap["refine_local(q16_step + p16 + cliff)"]["f2_loc"])),
    ]

    x = np.arange(len(items))
    w = 0.36
    f1_vals = [it[1] for it in items]
    f2_vals = [it[2] for it in items]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 3.85),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24},
    )

    b1 = ax1.bar(x - w / 2, f1_vals, width=w, color=NAVY, label="Fold 1 (TCP, 0 near)", zorder=3)
    b2 = ax1.bar(x + w / 2, f2_vals, width=w, color=AMBER, label="Fold 2 (CompSec, 4 near)", zorder=3)
    ax1.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax1.axvline(3.5, color="#94A3B8", linestyle=":", linewidth=1.0)
    ax1.set_ylim(0, 14.2)
    ax1.set_yticks([0, 3, 6, 9, 12])
    ax1.set_ylabel("Drift Documents Localized (/12)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=6.9)
    ax1.set_title("A. Fold 1 vs. Fold 2 Disparity", loc="left", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.0, frameon=False)

    for b in b1:
        v = int(b.get_height())
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v}", ha="center", va="bottom",
                 fontsize=7.0, color=NAVY, fontweight="bold")
    for b in b2:
        v = int(b.get_height())
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v}", ha="center", va="bottom",
                 fontsize=7.0, color=AMBER, fontweight="bold")

    ax1.text(1.5, 13.0, "first_alarm", ha="center", fontsize=7.2, color="#475569", fontweight="bold")
    ax1.text(5.5, 13.0, "Week 7 Decoding / Hybrid", ha="center", fontsize=7.2, color="#475569", fontweight="bold")

    # Panel B: Symmetric +-1 vs Strict post-onset [0,+1] on Fold 1
    audit_models = [
        ("Qwen\nbase\n(1st)", "qwen_base | first_alarm", "fold_1"),
        ("Qwen\nr16\n(1st)", "qwen_r16 | first_alarm", "fold_1"),
        ("Phi\nr16\n(1st)", "phi_r16 | first_alarm", "fold_1"),
        ("Phi\nAda\n(1st)", "phi_ada | first_alarm", "fold_1"),
        ("Phi\nAda\n(step)", "phi_ada | step_mle", "fold_1"),
        ("Qwen\nr16\n(step)", "qwen_r16 | step_mle", "fold_1"),
    ]
    x2 = np.arange(len(audit_models))
    sym_vals, strict_vals = [], []
    for _, vname, fold_key in audit_models:
        sub = variants[vname]["subgroups"]["by_fold"][fold_key]
        sym_vals.append(int(sub["localized_pm1"]))
        strict_vals.append(int(sub["localized_post01"]))

    b_sym = ax2.bar(x2 - w / 2, sym_vals, width=w, color=STEEL, label="Symmetric ±1", zorder=3)
    b_str = ax2.bar(x2 + w / 2, strict_vals, width=w, color=CRIMSON, label="Strict [0, +1]", zorder=3)
    ax2.grid(axis="y", color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)
    ax2.set_ylim(0, 14.2)
    ax2.set_yticks([0, 3, 6, 9, 12])
    ax2.set_ylabel("Fold 1 Drift Docs (/12)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in audit_models], fontsize=6.9)
    ax2.set_title("B. TCP Chunk-47 ±1 Mirage (Fold 1)", loc="left", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.0, frameon=False)

    for b in b_sym:
        v = int(b.get_height())
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v}", ha="center", va="bottom",
                 fontsize=7.0, color=STEEL, fontweight="bold")
    for b in b_str:
        v = int(b.get_height())
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v}", ha="center", va="bottom",
                 fontsize=7.0, color=CRIMSON, fontweight="bold")

    # Highlight Phi Ada mirage drop
    ax2.annotate(
        "−3 pre-onset\nTCP-47 hits",
        xy=(3.0 + w / 2, 6.4), xytext=(3.75, 10.6),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
        fontsize=6.5, color=CRIMSON, fontweight="bold", ha="center",
    )

    _save(fig, "fig3_fold_disparity")


def make_fig4_pareto_cost_accuracy(smap: dict[str, dict[str, str]]) -> None:
    """Overall success vs. LLM verification calls Pareto frontier."""
    points = [
        ("cheap_logreg_standalone | oof_llr", "cheap_logreg\n(standalone)", (14, 2)),
        ("cheap_hgb_standalone | oof_llr", "cheap_hgb\n(standalone)", (14, 4)),
        ("hybrid(cheap_logreg -> qwen_r16) | step_mle", "hybrid\n(logreg→q16)", (-12, -16)),
        ("hybrid(cheap_hgb -> phi_r16) | step_mle", "hybrid\n(hgb→p16)", (14, -6)),
        ("hybrid(cheap_hgb -> qwen_r16) | step_mle", "hybrid (hgb→q16)\n80.0%, 292 calls\n(MAE 1.09)", (14, -2)),
        ("qwen_base | first_alarm", "qwen_base\n(first_alarm)", (-14, -2)),
        ("qwen_r16 | first_alarm", "qwen_r16\n(first_alarm)", (-14, -2)),
        ("phi_r16 | step_mle", "phi_r16\n(step_mle)", (-14, -10)),
        ("qwen_r16 | step_mle", "qwen_r16\n(step_mle)", (-14, 0)),
        ("refine_local(q16_step + p16 + cliff)", "refine_local\n(q16+p16+cliff)", (-14, 3)),
    ]

    fa_colors = {0: TEAL, 1: STEEL, 2: AMBER, 3: CRIMSON}

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    ax.grid(True, color=LIGHT_GRAY, linestyle="--", linewidth=0.7, zorder=0)

    # Pareto frontier line: (0, 53.3) -> (264, 76.7) -> (292, 80.0) -> (913, 80.0)
    pareto_keys = [
        "cheap_hgb_standalone | oof_llr",
        "hybrid(cheap_logreg -> qwen_r16) | step_mle",
        "hybrid(cheap_hgb -> qwen_r16) | step_mle",
        "refine_local(q16_step + p16 + cliff)",
    ]
    px = [int(smap[k]["llm_calls"]) for k in pareto_keys]
    py = [float(smap[k]["overall_success"]) * 100.0 for k in pareto_keys]
    ax.plot(px, py, color=NAVY, linestyle="--", linewidth=1.5, alpha=0.75,
            label="Pareto frontier", zorder=2)

    # Shaded savings region
    ax.annotate(
        "68.0% fewer LLM calls\n(292 vs. 913) at peak 80.0%",
        xy=(602, 85.0), xytext=(602, 87.2),
        ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
    )
    ax.annotate(
        "", xy=(292, 85.0), xytext=(913, 85.0),
        arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.2),
    )

    for key, label, offset in points:
        r = smap[key]
        cx = int(r["llm_calls"])
        cy = float(r["overall_success"]) * 100.0
        fa = int(r["clean_fa"])
        mae = float(r["mae"])
        color = fa_colors.get(fa, CRIMSON)
        marker = "D" if "hybrid" in key or "refine_local" in key else "o"
        size = 95 if ("hybrid(cheap_hgb -> qwen_r16)" in key or "refine_local" in key) else 68
        ax.scatter([cx], [cy], s=size, color=color, marker=marker,
                   edgecolor="white", linewidth=1.0, zorder=5)
        ha = "right" if offset[0] < 0 else "left"
        va = "center" if abs(offset[1]) < 10 else ("top" if offset[1] < 0 else "bottom")
        ax.annotate(
            f"{label}\n(MAE {mae:.2f})" if "refine_local" in key else label,
            xy=(cx, cy), xytext=offset, textcoords="offset points",
            ha=ha, va=va, fontsize=6.9, color=DARK_TEXT,
            fontweight="bold" if cy >= 79.0 else "normal",
        )

    ax.set_xlim(-60, 1005)
    ax.set_ylim(31, 95)
    ax.set_xticks([0, 183, 292, 456, 685, 913])
    ax.set_xticklabels(["0\n(−100%)", "183\n(−80%)", "292\n(−68%)", "456\n(−50%)", "685\n(−25%)", "913\n(0%)"])
    ax.set_xlabel("LLM Verification Calls Across 30 Documents  (Cost Reduction vs. Full Evaluation)")
    ax.set_ylabel("Overall Success (% of 30 docs)")
    ax.set_title("Localization Accuracy vs. LLM Verification Cost (Pareto Frontier)", loc="left", pad=8)

    # Legend for clean FA count
    fa_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=8, label="0/6 clean FA"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=STEEL, markersize=8, label="1/6 clean FA"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON, markersize=8, label="3/6 clean FA"),
        plt.Line2D([0], [0], color=NAVY, linestyle="--", linewidth=1.4, label="Pareto frontier"),
    ]
    ax.legend(handles=fa_handles, loc="lower center", ncol=4, fontsize=7.5)

    _save(fig, "fig4_pareto_cost_accuracy")


def make_fig5_subgroup_heatmap(variants: dict[str, dict]) -> None:
    """Subgroup localization heatmap across drift type, length class, and clean accuracy."""
    cusum = _compute_cusum_subgroups()

    row_specs = [
        ("CUSUM (Best Traditional)", None),
        ("Qwen3:8B (Zero-Shot, 1st alarm)", "zs_qwen | first_alarm"),
        ("Qwen3 LoRA r16 (1st alarm)", "qwen_r16 | first_alarm"),
        ("Phi-4 LoRA r16 (step_mle)", "phi_r16 | step_mle"),
        ("Qwen3 LoRA r16 (step_mle)", "qwen_r16 | step_mle"),
        ("refine_local (q16+p16+cliff)", "refine_local(q16_step + p16 + cliff)"),
        ("hybrid (cheap_hgb→q16)", "hybrid(cheap_hgb -> qwen_r16) | step_mle"),
    ]
    col_labels = [
        "Abrupt\n(/6)", "Gradual\n(/6)", "Entity\n(/6)", "Stance\n(/6)",
        "Short\n(/8)", "Medium\n(/8)", "Long\n(/8)",
        "Clean Acc.\n(/6)",
    ]

    pct_mat = np.zeros((len(row_specs), len(col_labels)))
    text_mat: list[list[str]] = []

    for i, (_, vkey) in enumerate(row_specs):
        row_texts = []
        if vkey is None:
            pairs = [
                cusum["abrupt"], cusum["gradual"], cusum["entity"], cusum["stance"],
                cusum["short"], cusum["medium"], cusum["long"], cusum["clean"],
            ]
        else:
            sg = variants[vkey]["subgroups"]
            pairs = []
            for dt in ("abrupt", "gradual", "entity", "stance"):
                d = sg["by_drift_type"][dt]
                pairs.append((int(d["localized_pm1"]), int(d["n_drift"])))
            for lc in ("short", "medium", "long"):
                d = sg["by_length_class"][lc]
                pairs.append((int(d["localized_pm1"]), int(d["n_drift"])))
            ov = variants[vkey]["overall"]
            n_clean = int(ov["n_clean"])
            pairs.append((n_clean - int(ov["clean_false_alarm"]), n_clean))

        for j, (num, den) in enumerate(pairs):
            pct = 100.0 * num / den
            pct_mat[i, j] = pct
            row_texts.append(f"{num}/{den}\n{pct:.0f}%")
        text_mat.append(row_texts)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    im = ax.imshow(pct_mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.0)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[0] for r in row_specs], fontsize=8.0)
    ax.tick_params(length=0)

    # White cell borders + bold group separators
    for r in range(len(row_specs) + 1):
        ax.axhline(r - 0.5, color="white", linewidth=1.2)
    for c in range(len(col_labels) + 1):
        lw = 2.6 if c in (4, 7) else 1.2
        col = "#1E293B" if c in (4, 7) else "white"
        ax.axvline(c - 0.5, color=col, linewidth=lw)

    for i in range(len(row_specs)):
        for j in range(len(col_labels)):
            val = pct_mat[i, j]
            txt_color = "white" if val >= 62 else DARK_TEXT
            ax.text(j, i, text_mat[i][j], ha="center", va="center",
                    fontsize=7.3, color=txt_color, fontweight="bold")

    # Group header labels above top ticks
    for cx, grp in [(1.5, "DRIFT TYPE (LOC. ±1)"), (5.0, "LENGTH (LOC. ±1)"), (7.0, "CLEAN")]:
        ax.text(cx, -1.48, grp, ha="center", va="center", fontsize=7.0,
                color="#334155", fontweight="bold")

    # Remove spines for clean matrix look
    for sp in ax.spines.values():
        sp.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025)
    cbar.set_label("Rate (%)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_visible(False)

    _save(fig, "fig5_subgroup_heatmap")


def make_fig6_chunk_timelines(pilot, models) -> None:
    """Chunk-level judgment timelines for doc_0012, doc_0017, and doc_0006."""
    queried = _get_hgb_queried_chunks(pilot)

    panels = [
        ("doc_0012", "A. doc_0012 — Fold 2, Long Gradual (Computer security → PostgreSQL, gold onset = 47)", [(44, 45)]),
        ("doc_0017", "B. doc_0017 — Fold 1, Long Entity (TCP → QUIC, gold onset = 48) [±1 mirage]", []),
        ("doc_0006", "C. doc_0006 — Fold 2, Long Abrupt (Computer security → Scheduling, gold onset = 73)", [(44, 45)]),
    ]
    tracks = [
        ("qwen_base", "qwen_base", STEEL),
        ("qwen_r16", "qwen_r16", NAVY),
        ("phi_r16", "phi_r16", TEAL),
        ("phi_ada", "phi_ada", CRIMSON),
        ("hybrid_q16", "hybrid(hgb→q16)", PURPLE),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.9), gridspec_kw={"hspace": 0.62})

    for ax, (doc_id, title, hotspots) in zip(axes, panels):
        meta = pilot.manifest[doc_id]
        nc = int(meta["n_chunks"])
        gold = int(meta["onset"]["chunk"])

        # Background eligible band vs opening band (0..2)
        ax.axvspan(-0.5, 2.5, color="#F1F5F9", zorder=0)
        ax.axvspan(gold - 0.5, nc - 0.5, color="#ECFDF5", alpha=0.65, zorder=0)

        for lo, hi in hotspots:
            ax.axvspan(lo - 0.5, hi + 0.5, color="#FEF3C7", alpha=0.95, zorder=1)
            ax.text((lo + hi) / 2, len(tracks) - 0.25, "CompSec\n44–45",
                    ha="center", va="bottom", fontsize=6.4, color="#92400E", fontweight="bold")

        # Draw reference-opening text inside first panel
        if doc_id == "doc_0012":
            ax.text(1.0, 2.0, "Ref\n0–2", ha="center", va="center", fontsize=6.0, color="#64748B")

        for ti, (tkey, _, color) in enumerate(tracks):
            y_pos = len(tracks) - 1 - ti
            if tkey == "hybrid_q16":
                qset = queried[doc_id]
                # Faint gray markers for queried-but-accepted chunks
                acc_q = [c for c in sorted(qset) if models["qwen_r16"][(doc_id, c)]["drift"] == 0]
                if acc_q:
                    ax.scatter(acc_q, [y_pos] * len(acc_q), marker="|", s=45, color="#94A3B8", alpha=0.65, zorder=2)
                seq = [models["qwen_r16"][(doc_id, c)]["drift"] if c in qset else 0 for c in range(3, nc)]
                flagged = [c for c in range(3, nc) if seq[c - 3] == 1]
                step_pred, _ = decode_step_mle(seq)
            else:
                seq = [models[tkey][(doc_id, c)]["drift"] for c in range(3, nc)]
                flagged = [c for c in range(3, nc) if seq[c - 3] == 1]
                step_pred, _ = decode_step_mle(seq)

            # Thin baseline rail
            ax.plot([3, nc - 1], [y_pos, y_pos], color="#E2E8F0", linewidth=0.9, zorder=1)
            if flagged:
                ax.scatter(flagged, [y_pos] * len(flagged), marker="s", s=26, color=color,
                           edgecolor="none", zorder=3)
            if step_pred is not None:
                ax.scatter([step_pred], [y_pos], marker="^", s=44, color="#FACC15",
                           edgecolor="#1E293B", linewidth=0.7, zorder=5)

        ax.axvline(gold, color="#15803D", linestyle="--", linewidth=1.4, zorder=4)
        ax.text(gold + 0.5, len(tracks) - 0.25, f"Gold={gold}",
                ha="left", va="bottom", fontsize=6.6, color="#15803D", fontweight="bold")

        ax.set_xlim(-0.8, nc - 0.2)
        ax.set_ylim(-0.65, len(tracks) - 0.35)
        ax.set_yticks(np.arange(len(tracks)))
        ax.set_yticklabels([t[1] for t in reversed(tracks)], fontsize=7.6)
        ax.set_title(title, loc="left", pad=22, fontsize=8.8)
        ax.tick_params(axis="y", length=0)
        if ax is axes[-1]:
            ax.set_xlabel("0-Based 150-Word Chunk Index")

    legend_handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#334155", markersize=6.5, label="Flagged drift chunk"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#FACC15", markeredgecolor="#1E293B",
                   markersize=7.0, label="step_mle onset prediction"),
        plt.Line2D([0], [0], color="#15803D", linestyle="--", linewidth=1.4, label="Gold onset"),
        mpatches.Patch(color="#FEF3C7", label="CompSec aviation/e-ticket hotspot (44–45)"),
        mpatches.Patch(color="#ECFDF5", label="Post-onset region"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        bbox_to_anchor=(0.50, -0.07), fontsize=7.3, frameon=True,
    )
    _save(fig, "fig6_chunk_timelines")


def main() -> None:
    _apply_style()
    smap = _load_summary_map()
    cmap = _load_chunk_vs_first_map()
    variants = _load_experiment_variants()
    pilot = load_pilot_data()
    models = load_all_models(pilot)

    make_fig1_progression(smap)
    make_fig2_chunk_vs_first_alarm(cmap)
    make_fig3_fold_disparity(cmap, smap, variants)
    make_fig4_pareto_cost_accuracy(smap)
    make_fig5_subgroup_heatmap(variants)
    make_fig6_chunk_timelines(pilot, models)

    print("Generated 6 vector PDFs in figures/ and PNG previews in tmp/fig_previews/.")


if __name__ == "__main__":
    main()
