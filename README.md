# Topic Drift Detection in Long Computer-Science Documents

Detecting and localizing **abrupt**, **gradual**, **entity**, and **stance** drift onsets in long computer-science documents across a balanced, human-checked 30-document pilot benchmark (913 eligible 150-word chunks).

## Key Results (30-Document Pilot)

| Stage | Best Method | Localized /24 | Clean FA /6 | Overall Success | LLM Calls |
| --- | --- | ---: | ---: | ---: | ---: |
| Unsupervised baseline (Wk 4) | CUSUM (adjacent sim.) | 5 | 1 | 33.3% | 0 |
| Zero-shot LLM (Wk 4) | Qwen3:8B | 10 | 2 | 46.7% | 913 |
| Fine-tuning, `first_alarm` (Wk 5) | Qwen3-8B LoRA r=16 | 13 | 1 | 60.0% | 913 |
| Sequence decoding (Wk 7) | Phi-4-mini LoRA r=16 + `step_mle` | 16 | 1 | 70.0% | 913 |
| Sequence decoding (Wk 7) | Qwen3-8B LoRA r=16 + `step_mle` | 16 | 0 | 73.3% | 913 |
| Local refinement (Wk 7) | `refine_local(q16 + p16 + cliff)` | 18 | 0 | **80.0%** | 913 |
| 2-stage hybrid filter (Wk 7) | `hybrid(cheap_hgb -> qwen_r16)` | 18 | 0 | **80.0%** | **292 (-68.0%)** |

See [final_report.pdf](final_report.pdf) for the concise semester report (built from the template in [final_report.tex](final_report.tex)) and [report_week7.md](report_week7.md) for the full diagnostic audit and localization breakdown.

## Repository Structure

```text
data/              30 pilot docs, gold labels, manifest.jsonl, 11 raw Wikipedia articles, generation jobs
src/
  builders/        Benchmark construction scripts (abrupt, gradual, entity, stance, clean)
  notebooks/       Baseline, zero-shot LLM, ModernBERT, and Qwen/Phi fine-tuning notebooks
  localization/    Week 7 diagnostic audit, decoders, cheap filter, hybrid & refinement experiments
  report/          Reproducible figure generator (generate_figures.py) & export script
results/
  baselines/       Traditional unsupervised baseline outputs (Weeks 3-4)
  models/          Zero-shot LLM raw judgment logs & evaluations (Week 4)
  fine_tuning/     Two-fold Qwen3-8B & Phi-4-mini configs, training summaries, & held-out judgment logs
  diagnostics/     Fold disparity audit, chunk vs. first_alarm metrics, passage audit
  localization/    103 experimental variants (summary CSV, JSON, per-doc predictions, cheap features)
  comparisons/     Multi-model comparison tables
  scripts/         Reproducible LLM log evaluator
figures/           Vector PDF figures included in the final report
final_report.*     Final semester report (LaTeX source & compiled PDF)
report_week1-7.*   Weekly sub-reports
```

## Omitted Large Files

Binary fine-tuning checkpoints (`checkpoint_epoch_*/`, `adapter/`, `*.pt`, `*.safetensors`) and duplicated tokenizer JSON files (~3.6 GB total), local virtual environments (`.venv/`, `.venv-pelt/`), and temporary previews (`tmp/`) are intentionally excluded to stay within GitHub limits. All held-out 913-chunk `judgments.jsonl` logs, run configurations, SHA-256 verification hashes, and evaluation summaries are included so every reported metric can be reproduced directly.

## Quick Start & Verification

```powershell
# 1. Install Python dependencies (requires uv)
uv sync

# 2. Verify all 14 models, SHA-256 hashes, fold disjointness, and all 103 Week 7 variants
.venv\Scripts\python.exe -m src.localization.verify_all

# 3. Regenerate the 6 report figures (requires matplotlib)
.venv\Scripts\python.exe src\report\generate_figures.py
```

Expected output from `verify_all`:

```text
ALL VERIFICATION CHECKS PASSED
Verified models: 14 | Experimental variants: 103
```
