"""Export a clean, lightweight GitHub submission copy of the project.

Copies only necessary source code, dataset files, reports, figures, and
verified evaluation logs/summaries into `github_submission/`, strictly
excluding model weights, optimizer states, checkpoints, duplicated tokenizers,
virtual environments, IDE files, temporary previews, and old Git history.

Never modifies or deletes anything outside `github_submission/`.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "github_submission"

ROOT_FILES = [
    "final_report.tex",
    "final_report.pdf",
    "report_week1.md",
    "report_week1.tex",
    "report_week2.md",
    "report_week2.tex",
    "report_week3.md",
    "report_week3.tex",
    "report_week4.tex",
    "report_week5.md",
    "report_week5.tex",
    "report_week6.md",
    "report_week6.tex",
    "report_week6.pdf",
    "report_week7.md",
    "progress.tex",
    "report.md",
    "supervisor_briefing.md",
    "pyproject.toml",
    "uv.lock",
]

INCLUDED_DIRS = [
    "data",
    "src",
    "figures",
    "results",
]

FORBIDDEN_EXTS = {".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".pyc"}
FORBIDDEN_FILENAMES = {"tokenizer.json"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB strict safety limit (GitHub limit: 100 MB)

GITIGNORE_CONTENT = """\
# Virtual environments
.venv/
.venv-pelt/

# Python caches
__pycache__/
*.py[cod]
*$py.class

# IDE / OS
.idea/
.vscode/
.DS_Store
Thumbs.db

# Temporary files
tmp/

# LaTeX build artifacts
*.aux
*.log
*.out
*.toc
*.synctex.gz
*.fls
*.fdb_latexmk

# Model weights, optimizer states, checkpoints, and large tokenizers
*.pt
*.pth
*.safetensors
*.bin
*.ckpt
checkpoint_epoch_*/
adapter/
tokenizer.json
"""

README_CONTENT = """\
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
.venv\\Scripts\\python.exe -m src.localization.verify_all

# 3. Regenerate the 6 report figures (requires matplotlib)
.venv\\Scripts\\python.exe src\\report\\generate_figures.py
```

Expected output from `verify_all`:

```text
ALL VERIFICATION CHECKS PASSED
Verified models: 14 | Experimental variants: 103
```
"""


def _is_excluded_rel(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part == "__pycache__":
            return True
        if part == "adapter":
            return True
        if part.startswith("checkpoint_epoch_"):
            return True
    fname = rel_parts[-1]
    if fname in FORBIDDEN_FILENAMES:
        return True
    if Path(fname).suffix.lower() in FORBIDDEN_EXTS:
        return True
    return False


def _clear_dest_preserving_git() -> None:
    if not DEST.exists():
        DEST.mkdir(parents=True, exist_ok=True)
        return
    for child in DEST.iterdir():
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def export_submission() -> None:
    _clear_dest_preserving_git()

    copied_files: list[tuple[int, str]] = []

    # 1. Copy root allowlisted files
    for name in ROOT_FILES:
        src = ROOT / name
        assert src.is_file(), f"Missing expected root file: {src}"
        dst = DEST / name
        shutil.copy2(src, dst)
        copied_files.append((dst.stat().st_size, name))

    # 2. Copy allowlisted directories
    for dirname in INCLUDED_DIRS:
        src_dir = ROOT / dirname
        assert src_dir.is_dir(), f"Missing expected directory: {src_dir}"
        for path in sorted(src_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if _is_excluded_rel(rel.parts):
                continue
            # Keep src focused on code/notebooks (no stray caches or large artifacts)
            if dirname == "src" and path.suffix.lower() not in {".py", ".ipynb", ".md", ".txt"}:
                continue
            if dirname == "figures" and path.suffix.lower() != ".pdf":
                continue
            dst = DEST / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
            copied_files.append((dst.stat().st_size, rel.as_posix()))

    # 3. Write .gitignore and README.md
    for fname, content in [(".gitignore", GITIGNORE_CONTENT), ("README.md", README_CONTENT)]:
        dst = DEST / fname
        dst.write_text(content, encoding="utf-8", newline="\n")
        copied_files.append((dst.stat().st_size, fname))

    # 4. Strict safety verification
    for path in DEST.rglob("*"):
        if ".git" in path.relative_to(DEST).parts or not path.is_file():
            continue
        rel = path.relative_to(DEST)
        assert not _is_excluded_rel(rel.parts), f"Forbidden file leaked into export: {rel}"
        size = path.stat().st_size
        assert size <= MAX_FILE_BYTES, f"File exceeds 10 MB limit ({size} bytes): {rel}"

    total_bytes = sum(sz for sz, _ in copied_files)
    copied_files.sort(reverse=True)
    print(f"Exported {len(copied_files)} files to {DEST}")
    print(f"Total size: {total_bytes / (1024 * 1024):.2f} MB")
    print("Top 10 largest files:")
    for sz, rel_str in copied_files[:10]:
        print(f"  {sz / (1024 * 1024):6.2f} MB  {rel_str}")


if __name__ == "__main__":
    export_submission()
