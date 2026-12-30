"""Build the six clean pilot documents and check all thirty.

Wikipedia documents are cut from data/clean. Generated documents are read
from data/generated. assemble writes data/docs, data/labels, and appends
manifest lines. Documents doc_0001 through doc_0024 are left unchanged.

    python src/build_clean.py assemble
    python src/build_clean.py check
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
GENERATED_DIR = ROOT / "data" / "generated"
DOCS_DIR = ROOT / "data" / "docs"
LABELS_DIR = ROOT / "data" / "labels"
MANIFEST_PATH = ROOT / "data" / "manifest.jsonl"

CHUNK_WORDS = 150
ONSET_LOW = 0.15
ONSET_HIGH = 0.85
PROTECTED = {f"doc_{index:04d}" for index in range(1, 25)}

CLASS_BOUNDS = {
    "short": (1000, 2000),
    "medium": (3000, 6000),
    "long": (8000, 15000),
}

LIST_ITEM = re.compile(r"^(?:[*\u2022]\s+|-\s+|\d+\.\s+|IEN\s*#\d+)", re.IGNORECASE)

SPECS = [
    {
        "doc_id": "doc_0025",
        "length_class": "short",
        "seed": 5025,
        "source": "wikipedia",
        "base_file": "sec_dos_wikipedia.txt",
        "base_topic": "SEC",
        "base_title": "Denial-of-service attack",
        "cut": {"mode": "closest", "target": 1500},
    },
    {
        "doc_id": "doc_0026",
        "length_class": "short",
        "seed": 5026,
        "source": "llm_generated",
        "base_file": "sql_injection.txt",
        "base_topic": "SEC",
        "base_title": "SQL injection",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0027",
        "length_class": "medium",
        "seed": 5027,
        "source": "wikipedia",
        "base_file": "sec_cryptography_wikipedia.txt",
        "base_topic": "SEC",
        "base_title": "Cryptography",
        "cut": {"mode": "closest", "target": 5000},
    },
    {
        "doc_id": "doc_0028",
        "length_class": "medium",
        "seed": 5028,
        "source": "llm_generated",
        "base_file": "compiler_optimization.txt",
        "base_topic": "PL",
        "base_title": "Compiler optimization",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0029",
        "length_class": "long",
        "seed": 5029,
        "source": "llm_generated",
        "base_file": "distributed_consensus.txt",
        "base_topic": "NET",
        "base_title": "Distributed consensus",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0030",
        "length_class": "long",
        "seed": 5030,
        "source": "llm_generated",
        "base_file": "file_systems.txt",
        "base_topic": "OS",
        "base_title": "File systems",
        "cut": {"mode": "full"},
    },
]


def word_count(paragraphs: list[str]) -> int:
    return sum(len(paragraph.split()) for paragraph in paragraphs)


def is_prose(paragraph: str) -> bool:
    words = paragraph.split()
    letters = sum(character.isalpha() for character in paragraph)
    return letters >= 2 and len(words) >= 6


def ends_sentence(text: str) -> bool:
    core = re.sub(r"[\"'”’)\]]+$", "", text.rstrip())
    return core.endswith((".", "!", "?", ":"))


def is_heading(paragraph: str) -> bool:
    if not paragraph or not paragraph[0].isupper():
        return False
    words = paragraph.split()
    if not 1 <= len(words) <= 8:
        return False
    if ends_sentence(paragraph):
        return False
    return sum(character.isalpha() for character in paragraph) >= 2


def is_list_item(paragraph: str) -> bool:
    return LIST_ITEM.match(paragraph) is not None


def parsed_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


def load_paragraphs(spec: dict) -> list[str]:
    directory = CLEAN_DIR if spec["source"] == "wikipedia" else GENERATED_DIR
    text = (directory / spec["base_file"]).read_text(encoding="utf-8")
    paragraphs = [block for block in parsed_paragraphs(text) if is_prose(block)]
    if not paragraphs:
        raise SystemExit(f"{spec['base_file']} has no paragraphs")
    return paragraphs


def cut_closest(
    paragraphs: list[str], target: int, low: int, high: int, doc_id: str
) -> list[str]:
    best: list[str] | None = None
    best_count = -1
    chosen: list[str] = []
    count = 0
    for paragraph in paragraphs:
        extra = len(paragraph.split())
        if count + extra > high:
            break
        chosen.append(paragraph)
        count += extra
        if count >= low and (best is None or abs(count - target) < abs(best_count - target)):
            best = list(chosen)
            best_count = count
    if best is None:
        raise SystemExit(f"{doc_id}: cannot cut a base inside {low}-{high} words")
    return best


def prepare_base(paragraphs: list[str], spec: dict) -> list[str]:
    cut = spec["cut"]
    low, high = CLASS_BOUNDS[spec["length_class"]]
    if cut["mode"] == "full":
        count = word_count(paragraphs)
        if not low <= count <= high:
            raise SystemExit(
                f"{spec['doc_id']}: article has {count} words, outside {spec['length_class']}"
            )
        return list(paragraphs)
    if cut["mode"] == "closest":
        return cut_closest(paragraphs, cut["target"], low, high, spec["doc_id"])
    raise SystemExit(f"{spec['doc_id']}: unknown cut mode {cut['mode']}")


def render(paragraphs: list[str]) -> str:
    return "\n\n".join(paragraphs) + "\n"


def generation_record(spec: dict) -> dict:
    if spec["source"] == "wikipedia":
        return {"method": "paragraph_cut", "seed": spec["seed"]}
    return {
        "method": "llm_article",
        "prompt_id": "clean_v1",
        "model": "Grok 4.7",
        "seed": spec["seed"],
    }


def make_label(spec: dict, paragraphs: list[str]) -> dict:
    total = word_count(paragraphs)
    return {
        "doc_id": spec["doc_id"],
        "length_class": spec["length_class"],
        "n_words": total,
        "n_paragraphs": len(paragraphs),
        "n_chunks": total // CHUNK_WORDS,
        "drift": False,
        "drift_type": "clean",
        "onset": None,
        "base": {
            "topic": spec["base_topic"],
            "title": spec["base_title"],
            "source_type": spec["source"],
        },
        "generation": generation_record(spec),
        "validation": {"human_checked": False},
    }


def check_prose(doc_id: str, paragraphs: list[str]) -> None:
    if any(not paragraph.strip() or not is_prose(paragraph) for paragraph in paragraphs):
        raise SystemExit(f"{doc_id}: empty paragraph")
    for index, paragraph in enumerate(paragraphs):
        if is_heading(paragraph):
            raise SystemExit(f"{doc_id}: heading at paragraph {index}: {paragraph!r}")
        if is_list_item(paragraph):
            raise SystemExit(f"{doc_id}: list item at paragraph {index}: {paragraph!r}")


def validate_clean(text: str, label: dict) -> None:
    doc_id = label["doc_id"]
    paragraphs = parsed_paragraphs(text)
    if len(paragraphs) != label["n_paragraphs"]:
        raise SystemExit(
            f"{doc_id}: paragraph count {len(paragraphs)} != label {label['n_paragraphs']}"
        )
    check_prose(doc_id, paragraphs)
    total = word_count(paragraphs)
    if total != label["n_words"]:
        raise SystemExit(f"{doc_id}: word count {total} != label {label['n_words']}")
    low, high = CLASS_BOUNDS[label["length_class"]]
    if not low <= total <= high:
        raise SystemExit(f"{doc_id}: {total} words outside {label['length_class']}")
    if label["n_chunks"] != total // CHUNK_WORDS:
        raise SystemExit(f"{doc_id}: chunk count does not match the text")
    if label["drift"] is not False or label["drift_type"] != "clean" or label["onset"] is not None:
        raise SystemExit(f"{doc_id}: a clean document must have drift false and onset null")
    if label["validation"]["human_checked"] is not False:
        raise SystemExit(f"{doc_id}: human_checked must stay false until the text is read")
    method = label["generation"]["method"]
    if label["base"]["source_type"] == "wikipedia" and method != "paragraph_cut":
        raise SystemExit(f"{doc_id}: Wikipedia clean document must use paragraph_cut")
    if label["base"]["source_type"] == "llm_generated":
        if method != "llm_article" or label["generation"].get("model") != "Grok 4.7":
            raise SystemExit(f"{doc_id}: generated clean document must record Grok 4.7")
        if label["generation"].get("prompt_id") != "clean_v1":
            raise SystemExit(f"{doc_id}: generated clean document must use clean_v1")


def update_manifest(new_labels: list[dict]) -> None:
    kept: list[str] = []
    for doc_id in sorted(PROTECTED):
        label_path = LABELS_DIR / f"{doc_id}.json"
        if not label_path.exists():
            raise SystemExit(f"missing protected label {doc_id}")
        record = json.loads(label_path.read_text(encoding="utf-8"))
        kept.append(json.dumps(record, ensure_ascii=False))
    fresh = [json.dumps(label, ensure_ascii=False) for label in new_labels]
    MANIFEST_PATH.write_text("\n".join(kept + fresh) + "\n", encoding="utf-8")


def assemble_all() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    built: list[dict] = []
    print(f"{'doc':<10} {'class':<8} {'words':>7} {'source':<14}")
    for spec in SPECS:
        paragraphs = prepare_base(load_paragraphs(spec), spec)
        text = render(paragraphs)
        label = make_label(spec, paragraphs)
        validate_clean(text, label)
        doc_path = DOCS_DIR / f"{spec['doc_id']}.txt"
        label_path = LABELS_DIR / f"{spec['doc_id']}.json"
        doc_path.write_text(text, encoding="utf-8")
        label_path.write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        validate_clean(doc_path.read_text(encoding="utf-8"), json.loads(label_path.read_text(encoding="utf-8")))
        built.append(label)
        print(
            f"{label['doc_id']:<10} {label['length_class']:<8} {label['n_words']:>7} "
            f"{label['base']['source_type']:<14}"
        )
    update_manifest(built)
    print(f"\nDocuments: {DOCS_DIR}")
    print(f"Labels:    {LABELS_DIR}")
    print(f"Manifest:  {MANIFEST_PATH}")


def check_one(doc_id: str) -> None:
    label_path = LABELS_DIR / f"{doc_id}.json"
    doc_path = DOCS_DIR / f"{doc_id}.txt"
    if not label_path.exists() or not doc_path.exists():
        raise SystemExit(f"{doc_id}: missing document or label")
    label = json.loads(label_path.read_text(encoding="utf-8"))
    text = doc_path.read_text(encoding="utf-8")
    paragraphs = parsed_paragraphs(text)
    if len(paragraphs) != label["n_paragraphs"]:
        raise SystemExit(f"{doc_id}: paragraph count {len(paragraphs)} != label {label['n_paragraphs']}")
    check_prose(doc_id, paragraphs)
    total = word_count(paragraphs)
    if total != label["n_words"]:
        raise SystemExit(f"{doc_id}: word count {total} != label {label['n_words']}")
    low, high = CLASS_BOUNDS[label["length_class"]]
    if not low <= total <= high:
        raise SystemExit(f"{doc_id}: {total} words outside {label['length_class']}")
    if label["drift"]:
        onset = label.get("onset")
        if not isinstance(onset, dict):
            raise SystemExit(f"{doc_id}: drifted document is missing an onset")
        relative = onset["word"] / total
        if not ONSET_LOW <= relative <= ONSET_HIGH:
            raise SystemExit(f"{doc_id}: onset fraction {relative:.3f} outside 0.15-0.85")
        if onset["word"] != word_count(paragraphs[: onset["paragraph"]]):
            raise SystemExit(f"{doc_id}: onset word does not match the text")
    else:
        if label.get("drift_type") != "clean" or label.get("onset") is not None:
            raise SystemExit(f"{doc_id}: clean document must have drift false and onset null")


def check_all() -> None:
    if not MANIFEST_PATH.exists():
        raise SystemExit("manifest is missing")
    lines = [line for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 30:
        raise SystemExit(f"manifest has {len(lines)} lines, expected 30")
    seen = []
    for line in lines:
        record = json.loads(line)
        doc_id = record["doc_id"]
        seen.append(doc_id)
        label = json.loads((LABELS_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))
        if label["validation"]["human_checked"] != record["validation"]["human_checked"]:
            raise SystemExit(f"{doc_id}: manifest check flag does not match the label")
        check_one(doc_id)
        print(f"pass {doc_id} {label['drift_type']} {label['n_words']}")
    expected = [f"doc_{index:04d}" for index in range(1, 31)]
    if seen != expected:
        raise SystemExit("manifest is not doc_0001 through doc_0030 in order")
    print("\n30 documents passed")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "assemble"
    if command == "assemble":
        assemble_all()
    elif command == "check":
        check_all()
    else:
        raise SystemExit("usage: python src/build_clean.py assemble|check")


if __name__ == "__main__":
    main()
