"""Verified data loader for the 30-document pilot, canonical folds, and 14 model runs."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "manifest.jsonl"
DOCS_DIR = ROOT / "data" / "docs"
QWEN_BASELINE_CONFIG = ROOT / "results" / "fine_tuning" / "qwen" / "qwen_nf4_baseline" / "configuration.json"

FINE_TUNED_PATHS: dict[str, list[Path]] = {
    "qwen_base": [ROOT / "results/fine_tuning/qwen/qwen_nf4_baseline/judgments.jsonl"],
    "qwen_r4": [
        ROOT / "results/fine_tuning/qwen/rank_4/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/qwen/rank_4/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "qwen_r8": [
        ROOT / "results/fine_tuning/qwen/rank_8/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/qwen/rank_8/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "qwen_r16": [
        ROOT / "results/fine_tuning/qwen/rank_16/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/qwen/rank_16/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "qwen_ada": [
        ROOT / "results/fine_tuning/qwen/qwen_adalora_complete/target_rank_8/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/qwen/qwen_adalora_complete/target_rank_8/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "phi_r4": [
        ROOT / "results/fine_tuning/phi4/rank_4/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/phi4/rank_4/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "phi_r8": [
        ROOT / "results/fine_tuning/phi4/rank_8/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/phi4/rank_8/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "phi_r16": [
        ROOT / "results/fine_tuning/phi4/rank_16/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/phi4/rank_16/fold_2/held_out_evaluation/judgments.jsonl",
    ],
    "phi_ada": [
        ROOT / "results/fine_tuning/phi4/phi_adalora_complete/target_rank_8/fold_1/held_out_evaluation/judgments.jsonl",
        ROOT / "results/fine_tuning/phi4/phi_adalora_complete/target_rank_8/fold_2/held_out_evaluation/judgments.jsonl",
    ],
}

ZERO_SHOT_PATHS: dict[str, Path] = {
    "zs_gemma": ROOT / "results/models/gemma/gemma_schema_evaluation_20261104T151625Z_932b680c.json",
    "zs_qwen": ROOT / "results/models/qwen/qwen_evaluation.json",
    "zs_phi": ROOT / "results/models/phi/phi_evaluation.json",
    "zs_mistral": ROOT / "results/models/mistral/mistral_evaluation.json",
    "zs_nemotron": ROOT / "results/models/nemotron/nemotron_evaluation.json",
}


@dataclass(frozen=True)
class PilotData:
    """Verified pilot documents, manifest metadata, and source-grouped folds."""

    manifest: dict[str, dict[str, Any]]
    chunks: dict[str, list[str]]
    folds: dict[str, dict[str, list[str]]]
    chunk_size: int
    reference_chunks: int
    expected_keys: set[tuple[str, int]]


def _source_titles(doc_ids: set[str], manifest: dict[str, dict[str, Any]]) -> set[str]:
    titles: set[str] = set()
    for doc_id in doc_ids:
        for field in ("base", "foreign"):
            src = manifest[doc_id].get(field)
            if isinstance(src, dict) and src.get("title"):
                titles.add(src["title"])
    return titles


def load_pilot_data() -> PilotData:
    """Load and SHA-256-verify manifest, documents, 150-word chunks, and folds."""
    cfg = json.loads(QWEN_BASELINE_CONFIG.read_text(encoding="utf-8"))
    definition = cfg["definition"]
    chunk_size = int(definition["chunk_size"])
    reference_chunks = int(definition["reference_chunks"])
    assert chunk_size == 150 and reference_chunks == 3

    manifest_bytes = MANIFEST_PATH.read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == definition["manifest_sha256"]

    manifest_rows = [
        json.loads(line)
        for line in manifest_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    manifest = {row["doc_id"]: row for row in manifest_rows}
    assert len(manifest) == 30

    chunks: dict[str, list[str]] = {}
    for doc_id, expected_hash in sorted(definition["document_sha256"].items()):
        text = (DOCS_DIR / f"{doc_id}.txt").read_text(encoding="utf-8")
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == expected_hash, doc_id
        words = text.split()
        doc_chunks = [
            " ".join(words[i : i + chunk_size])
            for i in range(0, len(words) - chunk_size + 1, chunk_size)
        ]
        assert len(doc_chunks) == manifest[doc_id]["n_chunks"], doc_id
        chunks[doc_id] = doc_chunks

    assert set(chunks) == set(manifest)

    folds = definition["folds"]
    all_ids = set(manifest)
    for fold_name, split in folds.items():
        train_ids = set(split["train_ids"])
        test_ids = set(split["test_ids"])
        assert len(train_ids) == 15 and len(test_ids) == 15, fold_name
        assert train_ids.isdisjoint(test_ids), fold_name
        assert (train_ids | test_ids) == all_ids, fold_name
        assert _source_titles(train_ids, manifest).isdisjoint(
            _source_titles(test_ids, manifest)
        ), f"Source title overlap in {fold_name}"
        train_chunks = {c for d in train_ids for c in chunks[d]}
        test_chunks = {c for d in test_ids for c in chunks[d]}
        assert train_chunks.isdisjoint(test_chunks), f"Chunk overlap in {fold_name}"

    expected_keys = {
        (doc_id, idx)
        for doc_id, doc_chunks in chunks.items()
        for idx in range(reference_chunks, len(doc_chunks))
    }
    assert len(expected_keys) == 913

    return PilotData(
        manifest=manifest,
        chunks=chunks,
        folds=folds,
        chunk_size=chunk_size,
        reference_chunks=reference_chunks,
        expected_keys=expected_keys,
    )


def _load_jsonl_model(paths: list[Path], expected_keys: set[tuple[str, int]]) -> dict[tuple[str, int], dict[str, Any]]:
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["doc_id"], int(row["chunk_index"]))
            assert key in expected_keys, f"Unexpected key {key} in {path}"
            assert key not in records, f"Duplicate key {key} in {path}"
            j = row["judgment"]
            records[key] = {
                "drift": 0 if j["consistent"] else 1,
                "drift_type": str(j["drift_type"]),
                "confidence": float(j["confidence"]),
            }
    assert set(records) == expected_keys, f"Incomplete records from {paths}"
    return records


def _load_zs_eval_model(
    path: Path, pilot: PilotData
) -> dict[tuple[str, int], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for doc_row in data["documents"]:
        doc_id = doc_row["doc_id"]
        flagged = set(doc_row["flagged_chunks"])
        for idx in range(pilot.reference_chunks, len(pilot.chunks[doc_id])):
            is_drift = 1 if idx in flagged else 0
            records[(doc_id, idx)] = {
                "drift": is_drift,
                "drift_type": "drift" if is_drift else "none",
                "confidence": 1.0 if is_drift else 0.0,
            }
    assert set(records) == pilot.expected_keys, f"Incomplete ZS records in {path}"
    return records


def load_all_models(pilot: PilotData) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:
    """Load and verify all 14 completed models (9 fine-tuned + 5 zero-shot)."""
    models: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for name, paths in FINE_TUNED_PATHS.items():
        models[name] = _load_jsonl_model(paths, pilot.expected_keys)
    for name, path in ZERO_SHOT_PATHS.items():
        models[name] = _load_zs_eval_model(path, pilot)
    return models
