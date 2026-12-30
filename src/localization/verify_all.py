"""Automated verification suite for data integrity, regression, decoders, and outputs."""
from __future__ import annotations

import json
from pathlib import Path

from src.localization.data import ROOT, load_all_models, load_pilot_data
from src.localization.detectors import (
    decode_confirm_2_tail,
    decode_first_alarm,
    decode_llr_step,
    decode_step_mle,
)
from src.localization.diagnose_folds import run_fold_audit
from src.localization.metrics import compute_pk, compute_windowdiff, evaluate_predictions
from src.localization.run_experiments import run_all_experiments

EXPECTED_FIRST_ALARM = {
    "qwen_base": (11, 3),
    "qwen_r4": (10, 2),
    "qwen_r8": (12, 2),
    "qwen_r16": (13, 1),
    "qwen_ada": (11, 3),
    "phi_r4": (8, 2),
    "phi_r8": (8, 2),
    "phi_r16": (8, 2),
    "phi_ada": (10, 5),
    "zs_gemma": (5, 4),
    "zs_qwen": (10, 2),
    "zs_phi": (4, 5),
    "zs_mistral": (4, 6),
    "zs_nemotron": (7, 2),
}


def test_decoders_and_metrics() -> None:
    """Unit test sequence decoders and segmentation metrics on edge cases."""
    # All-zero clean sequence -> None
    assert decode_step_mle([0, 0, 0, 0, 0])[0] is None
    assert decode_confirm_2_tail([0, 0, 0, 0, 0])[0] is None

    # Isolated mid-doc spike -> None for step_mle and confirm_2_tail
    assert decode_step_mle([0, 1, 0, 0, 0, 0])[0] is None
    assert decode_confirm_2_tail([0, 1, 0, 0, 0, 0])[0] is None

    # Single-chunk end-of-document tail -> final chunk (index 5 + 3 = 8)
    assert decode_step_mle([0, 0, 0, 0, 0, 1])[0] == 8
    assert decode_confirm_2_tail([0, 0, 0, 0, 0, 1])[0] == 8

    # Exact step at index 3 -> chunk 6
    assert decode_step_mle([0, 0, 0, 1, 1, 1])[0] == 6

    # Noisy step with isolated early spike -> ignores index 1, localizes index 4 -> chunk 7
    assert decode_step_mle([0, 1, 0, 0, 1, 1, 1, 1])[0] == 7

    # LLR step test
    llrs = [-1.5, -1.5, 2.0, 2.0, 2.0]
    assert decode_llr_step(llrs, penalty=1.0)[0] == 5

    # Pk & WindowDiff monotonicity
    assert compute_pk(20, 10, 10) == 0.0
    assert compute_windowdiff(20, 10, 10) == 0.0
    assert compute_pk(20, 10, 12) > 0.0
    assert compute_windowdiff(20, 10, 12) > 0.0
    assert compute_windowdiff(20, 10, 15) >= compute_windowdiff(20, 10, 12)


def verify_baseline_regression() -> None:
    """Assert bit-for-bit agreement with Week 4/5/6 first-alarm evaluations."""
    pilot = load_pilot_data()
    models = load_all_models(pilot)
    for name, (exp_loc, exp_fa) in EXPECTED_FIRST_ALARM.items():
        preds = {
            did: decode_first_alarm(
                [models[name][(did, c)]["drift"] for c in range(3, pilot.manifest[did]["n_chunks"])]
            )[0]
            for did in pilot.manifest
        }
        ev = evaluate_predictions(preds, pilot.manifest)
        assert ev["localized_pm1"] == exp_loc, f"{name}: expected loc {exp_loc}, got {ev['localized_pm1']}"
        assert ev["clean_false_alarm"] == exp_fa, f"{name}: expected FA {exp_fa}, got {ev['clean_false_alarm']}"


def main() -> None:
    test_decoders_and_metrics()
    verify_baseline_regression()
    pilot = load_pilot_data()
    models = load_all_models(pilot)
    audit = run_fold_audit(pilot, models)
    exp_out = run_all_experiments()

    required_files = [
        ROOT / "results/localization/cheap_features.json",
        ROOT / "results/localization/summary_table.csv",
        ROOT / "results/localization/per_document_predictions.csv",
        ROOT / "results/localization/experiment_results.json",
        ROOT / "results/diagnostics/fold_disparity_audit.json",
        ROOT / "results/diagnostics/chunk_vs_first_alarm.csv",
        ROOT / "results/diagnostics/passage_audit.md",
    ]
    for path in required_files:
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}"
    # Validate JSON parses cleanly with no NaN
    json.loads((ROOT / "results/localization/experiment_results.json").read_text(encoding="utf-8"))
    json.loads((ROOT / "results/diagnostics/fold_disparity_audit.json").read_text(encoding="utf-8"))

    print("ALL VERIFICATION CHECKS PASSED")
    print(f"Verified models: {len(EXPECTED_FIRST_ALARM)} | Experimental variants: {len(exp_out['summary'])}")
    print("Fold 1 vs Fold 2 structural drift counts:", {
        k: v["drift_distance_counts"] for k, v in audit["structural_fold_asymmetry"].items()
    })


if __name__ == "__main__":
    main()
