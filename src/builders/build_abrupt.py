"""Build the six abrupt pilot documents from cleaned Wikipedia articles.

Reads data/clean/, writes data/docs/, data/labels/, and data/manifest.jsonl.
Originals in data/raw/ and data/clean/ are left untouched.

Run from the project root:

    python src/build_abrupt.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DOCS_DIR = ROOT / "data" / "docs"
LABELS_DIR = ROOT / "data" / "labels"
MANIFEST_PATH = ROOT / "data" / "manifest.jsonl"

CHUNK_WORDS = 150
ONSET_LOW = 0.15
ONSET_HIGH = 0.85
LENGTH_TOLERANCE = 0.15

CLASS_BOUNDS = {
    "short": (1000, 2000),
    "medium": (3000, 6000),
    "long": (8000, 15000),
}

LIST_ITEM = re.compile(r"^(?:[*\u2022]\s+|-\s+|\d+\.\s+|IEN\s*#\d+)", re.IGNORECASE)

SPECS = [
    {
        "doc_id": "doc_0001",
        "length_class": "short",
        "distance": "near",
        "seed": 1001,
        "base_file": "os_scheduling_wikipedia.txt",
        "foreign_file": "db_postgresql_wikipedia.txt",
        "base_topic": "OS",
        "base_title": "Process scheduling",
        "foreign_topic": "DB",
        "foreign_title": "PostgreSQL",
        "cut": {"mode": "closest", "target": 1500},
    },
    {
        "doc_id": "doc_0002",
        "length_class": "short",
        "distance": "far",
        "seed": 1002,
        "base_file": "ml_linear_regression_wikipedia.txt",
        "foreign_file": "net_tcp_wikipedia.txt",
        "base_topic": "ML",
        "base_title": "Linear regression",
        "foreign_topic": "NET",
        "foreign_title": "TCP",
        "cut": {"mode": "closest", "target": 1500},
    },
    {
        "doc_id": "doc_0003",
        "length_class": "medium",
        "distance": "near",
        "seed": 1003,
        "base_file": "os_virtual_memory_wikipedia.txt",
        "foreign_file": "db_btree_wikipedia.txt",
        "base_topic": "OS",
        "base_title": "Virtual memory",
        "foreign_topic": "DB",
        "foreign_title": "B-tree",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0004",
        "length_class": "medium",
        "distance": "far",
        "seed": 1004,
        "base_file": "net_dns_wikipedia.txt",
        "foreign_file": "ml_neural_network_wikipedia.txt",
        "base_topic": "NET",
        "base_title": "DNS",
        "foreign_topic": "ML",
        "foreign_title": "Neural network",
        "cut": {"mode": "max", "maximum": 6000},
    },
    {
        "doc_id": "doc_0005",
        "length_class": "long",
        "distance": "far",
        "seed": 1005,
        "base_file": "net_tcp_wikipedia.txt",
        "foreign_file": "sec_cryptography_wikipedia.txt",
        "base_topic": "NET",
        "base_title": "TCP",
        "foreign_topic": "SEC",
        "foreign_title": "Cryptography",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0006",
        "length_class": "long",
        "distance": "far",
        "seed": 1006,
        "base_file": "sec_computer_security_wikipedia.txt",
        "foreign_file": "os_scheduling_wikipedia.txt",
        "base_topic": "SEC",
        "base_title": "Computer security",
        "foreign_topic": "OS",
        "foreign_title": "Process scheduling",
        "cut": {"mode": "full"},
    },
]


def word_count(paragraphs: list[str]) -> int:
    return sum(len(paragraph.split()) for paragraph in paragraphs)


def is_prose(paragraph: str) -> bool:
    words = paragraph.split()
    letters = sum(character.isalpha() for character in paragraph)
    return letters >= 2 and len(words) >= 6


def load_paragraphs(filename: str) -> list[str]:
    text = (CLEAN_DIR / filename).read_text(encoding="utf-8")
    paragraphs = [
        block.strip()
        for block in re.split(r"\n\s*\n", text)
        if block.strip() and is_prose(block.strip())
    ]
    if not paragraphs:
        raise SystemExit(f"{filename} has no paragraphs")
    return paragraphs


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


def prepare_base(paragraphs: list[str], spec: dict) -> list[str]:
    cut = spec["cut"]
    low, high = CLASS_BOUNDS[spec["length_class"]]
    mode = cut["mode"]
    if mode == "full":
        count = word_count(paragraphs)
        if not low <= count <= high:
            raise SystemExit(
                f"{spec['doc_id']}: full base has {count} words, outside {spec['length_class']}"
            )
        return list(paragraphs)
    if mode == "closest":
        return cut_closest(paragraphs, cut["target"], low, high, spec["doc_id"])
    if mode == "max":
        return trim_max(paragraphs, cut["maximum"], low, spec["doc_id"])
    raise SystemExit(f"{spec['doc_id']}: unknown cut mode {mode}")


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


def trim_max(paragraphs: list[str], maximum: int, minimum: int, doc_id: str) -> list[str]:
    chosen: list[str] = []
    count = 0
    for paragraph in paragraphs:
        extra = len(paragraph.split())
        if count + extra > maximum:
            break
        chosen.append(paragraph)
        count += extra
    if count < minimum:
        raise SystemExit(
            f"{doc_id}: trimmed base has {count} words, below the class minimum {minimum}"
        )
    return chosen


def paragraph_lengths(paragraphs: list[str]) -> list[int]:
    return [len(paragraph.split()) for paragraph in paragraphs]


def prefix_sums(lengths: list[int]) -> list[int]:
    totals = [0]
    for length in lengths:
        totals.append(totals[-1] + length)
    return totals


def plan_fill(
    onset_words: int,
    foreign_lengths: list[int],
    foreign_prefix: list[int],
    start: int,
    target: int,
    length_class: str,
) -> tuple[int, int] | None:
    """Return (foreign paragraphs used, total words) when the fill is valid."""
    low, high = CLASS_BOUNDS[length_class]
    total = onset_words
    used = 0
    for length in foreign_lengths[start:]:
        if total >= target:
            break
        nxt = total + length
        if nxt > high and total >= low:
            break
        total = nxt
        used += 1
    if used == 0 or not low <= total <= high:
        return None
    if abs(total - target) / target > LENGTH_TOLERANCE:
        return None
    relative = onset_words / total
    if not ONSET_LOW <= relative <= ONSET_HIGH:
        return None
    end = start + used
    if foreign_prefix[end] - foreign_prefix[start] != total - onset_words:
        return None
    return used, total


def choose_splice(
    base: list[str], foreign: list[str], seed: int, length_class: str
) -> tuple[list[str], int]:
    base_lengths = paragraph_lengths(base)
    foreign_lengths = paragraph_lengths(foreign)
    base_prefix = prefix_sums(base_lengths)
    foreign_prefix = prefix_sums(foreign_lengths)
    target = base_prefix[-1]

    candidates: list[tuple[int, int, int]] = []
    for onset_idx in range(1, len(base)):
        onset_words = base_prefix[onset_idx]
        needed = target - onset_words
        if needed <= 0:
            continue
        for start in range(1, len(foreign)):
            if foreign_prefix[-1] - foreign_prefix[start] < needed:
                break
            planned = plan_fill(
                onset_words, foreign_lengths, foreign_prefix, start, target, length_class
            )
            if planned is not None:
                candidates.append((onset_idx, start, planned[0]))

    if not candidates:
        return [], -1

    rng = random.Random(seed)
    onset_idx, start, used = rng.choice(candidates)
    return base[:onset_idx] + foreign[start : start + used], onset_idx


def render(paragraphs: list[str]) -> str:
    return "\n\n".join(paragraphs) + "\n"


def parsed_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


def make_label(spec: dict, paragraphs: list[str], onset_idx: int) -> dict:
    onset_words = word_count(paragraphs[:onset_idx])
    total = word_count(paragraphs)
    relative = onset_words / total
    return {
        "doc_id": spec["doc_id"],
        "length_class": spec["length_class"],
        "n_words": total,
        "n_paragraphs": len(paragraphs),
        "n_chunks": total // CHUNK_WORDS,
        "drift": True,
        "drift_type": "abrupt",
        "distance": spec["distance"],
        "onset": {
            "paragraph": onset_idx,
            "word": onset_words,
            "chunk": onset_words // CHUNK_WORDS,
            "relative_position": round(relative, 3),
        },
        "base": {
            "topic": spec["base_topic"],
            "title": spec["base_title"],
            "source_type": "wikipedia",
        },
        "foreign": {
            "topic": spec["foreign_topic"],
            "title": spec["foreign_title"],
            "source_type": "wikipedia",
        },
        "generation": {"method": "paragraph_splice", "seed": spec["seed"]},
        "validation": {"human_checked": False},
    }


def validate(text: str, label: dict) -> None:
    doc_id = label["doc_id"]
    paragraphs = parsed_paragraphs(text)
    if len(paragraphs) != label["n_paragraphs"]:
        raise SystemExit(
            f"{doc_id}: paragraph count {len(paragraphs)} != label {label['n_paragraphs']}"
        )
    if any(not paragraph.strip() or not is_prose(paragraph) for paragraph in paragraphs):
        raise SystemExit(f"{doc_id}: empty paragraph")
    for index, paragraph in enumerate(paragraphs):
        if is_heading(paragraph):
            raise SystemExit(f"{doc_id}: heading at paragraph {index}: {paragraph!r}")
        if is_list_item(paragraph):
            raise SystemExit(f"{doc_id}: list item at paragraph {index}: {paragraph!r}")

    total = word_count(paragraphs)
    if total != label["n_words"]:
        raise SystemExit(f"{doc_id}: word count {total} != label {label['n_words']}")
    low, high = CLASS_BOUNDS[label["length_class"]]
    if not low <= total <= high:
        raise SystemExit(f"{doc_id}: {total} words outside {label['length_class']}")

    onset = label["onset"]
    onset_idx = onset["paragraph"]
    onset_words = word_count(paragraphs[:onset_idx])
    if onset_words != onset["word"]:
        raise SystemExit(f"{doc_id}: onset word {onset_words} != label {onset['word']}")
    relative = onset_words / total
    if not ONSET_LOW <= relative <= ONSET_HIGH:
        raise SystemExit(f"{doc_id}: onset fraction {relative:.3f} outside 0.15-0.85")
    if abs(onset["relative_position"] - round(relative, 3)) > 0.001:
        raise SystemExit(f"{doc_id}: stored onset fraction does not match the text")
    if onset["chunk"] != onset_words // CHUNK_WORDS:
        raise SystemExit(f"{doc_id}: onset chunk does not match {CHUNK_WORDS}-word chunks")
    if label["n_chunks"] != total // CHUNK_WORDS:
        raise SystemExit(f"{doc_id}: chunk count does not match the text")
    if label["drift"] is not True or label["drift_type"] != "abrupt":
        raise SystemExit(f"{doc_id}: label is not an abrupt drift document")
    if label["validation"]["human_checked"] is not False:
        raise SystemExit(f"{doc_id}: human_checked must stay false until the splice is read")


def build_spec(spec: dict) -> tuple[str, dict]:
    base = prepare_base(load_paragraphs(spec["base_file"]), spec)
    foreign = load_paragraphs(spec["foreign_file"])
    paragraphs, onset_idx = choose_splice(base, foreign, spec["seed"], spec["length_class"])
    if not paragraphs:
        raise SystemExit(
            f"{spec['doc_id']}: no splice keeps the onset inside 0.15-0.85 "
            f"and the length inside {spec['length_class']}"
        )
    text = render(paragraphs)
    label = make_label(spec, paragraphs, onset_idx)
    validate(text, label)
    return text, label


def main() -> None:
    built = [build_spec(spec) for spec in SPECS]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_lines: list[str] = []
    print(f"{'doc':<10} {'class':<8} {'distance':<8} {'words':>7} {'onset':>8} {'fraction':>8}")
    for spec, (text, label) in zip(SPECS, built):
        doc_path = DOCS_DIR / f"{spec['doc_id']}.txt"
        label_path = LABELS_DIR / f"{spec['doc_id']}.json"
        doc_path.write_text(text, encoding="utf-8")
        label_path.write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        reread = doc_path.read_text(encoding="utf-8")
        reread_label = json.loads(label_path.read_text(encoding="utf-8"))
        validate(reread, reread_label)
        manifest_lines.append(json.dumps(label, ensure_ascii=False))
        onset = label["onset"]
        print(
            f"{label['doc_id']:<10} {label['length_class']:<8} {label['distance']:<8} "
            f"{label['n_words']:>7} {onset['paragraph']:>8} {onset['relative_position']:>8.3f}"
        )

    MANIFEST_PATH.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"\nDocuments: {DOCS_DIR}")
    print(f"Labels:    {LABELS_DIR}")
    print(f"Manifest:  {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
