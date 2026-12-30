# Results directory

Start with [full-pilot comparisons](comparisons/llm_full_pilot_comparison.md) or the [matched comparison including Gemini](comparisons/llm_matched_subset_comparison.md).

```text
results/
  baselines/               Traditional detector predictions and bundles
  models/
    gemini/                Partial API experiment
    gemma/                 Schema-constrained experiment
      prompt_only/         Earlier prompt-only experiment
    qwen/                  Configuration, raw log, evaluation
    llama/                 Setup, raw log, evaluation
    mistral/               Setup, raw log, evaluation and CSV
    nemotron/              Nano 4B full pilot; Ultra partial checkpoints excluded
    phi/                   Setup, raw log, evaluation and CSV
      diagnostics/         Synthetic checks, excluded from benchmark
      archive/             Extra setup checkpoint, excluded from evaluation
  comparisons/             Current summary tables and comparison CSVs
    archive/               Earlier Qwen/Llama-only comparison
  scripts/                 Reproducible evaluation script
  file_index.json          Original filename to current relative path
```

Run from the project root:

```powershell
.venv-pelt\Scripts\python.exe results/scripts/evaluate_uploaded_llms.py
```

The evaluator verifies records and regenerates evaluations and comparison tables without model calls. Raw logs and checkpoint contents were preserved during reorganization. Historical notebook outputs and saved provenance can still mention original paths; local notebook code and report artifact references use the new layout. Kaggle export paths remain independent of this local organization.
