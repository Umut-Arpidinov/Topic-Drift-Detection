"""Build the six entity pilot documents.

prepare writes one job file per document under data/entity_jobs/.
Each tail paragraph has an empty rewrite field. Rewrites are filled in order.
assemble writes data/docs/, data/labels/, and appends lines to data/manifest.jsonl.
Documents doc_0001 through doc_0012 are left unchanged.

Run from the project root:

    python src/build_entity.py prepare
    python src/build_entity.py assemble
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
DOCS_DIR = ROOT / "data" / "docs"
LABELS_DIR = ROOT / "data" / "labels"
JOBS_DIR = ROOT / "data" / "entity_jobs"
MANIFEST_PATH = ROOT / "data" / "manifest.jsonl"

CHUNK_WORDS = 150
ONSET_LOW = 0.15
ONSET_HIGH = 0.85
PROMPT_ID = "entity_v1"
MODEL = "Grok 4.7"
PROTECTED = {f"doc_{index:04d}" for index in range(1, 13)}

CLASS_BOUNDS = {
    "short": (1000, 2000),
    "medium": (3000, 6000),
    "long": (8000, 15000),
}

LIST_ITEM = re.compile(r"^(?:[*\u2022]\s+|-\s+|\d+\.\s+|IEN\s*#\d+)", re.IGNORECASE)

SPECS = [
    {
        "doc_id": "doc_0013",
        "length_class": "short",
        "seed": 3013,
        "base_file": "db_btree_wikipedia.txt",
        "base_topic": "DB",
        "base_title": "B-tree",
        "old_names": ["B-tree", "B-trees", "B tree"],
        "new_entity": "LSM-tree",
        "cut": {"mode": "closest", "target": 1500},
    },
    {
        "doc_id": "doc_0014",
        "length_class": "short",
        "seed": 3014,
        "base_file": "net_tcp_wikipedia.txt",
        "base_topic": "NET",
        "base_title": "TCP",
        "old_names": ["TCP", "Transmission Control Protocol"],
        "new_entity": "QUIC",
        "cut": {"mode": "closest", "target": 1500},
    },
    {
        "doc_id": "doc_0015",
        "length_class": "medium",
        "seed": 3015,
        "base_file": "db_postgresql_wikipedia.txt",
        "base_topic": "DB",
        "base_title": "PostgreSQL",
        "old_names": ["PostgreSQL", "Postgres"],
        "new_entity": "MongoDB",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0016",
        "length_class": "medium",
        "seed": 3016,
        "base_file": "net_dns_wikipedia.txt",
        "base_topic": "NET",
        "base_title": "DNS",
        "old_names": ["DNS", "Domain Name System"],
        "new_entity": "Consul",
        "cut": {"mode": "closest", "target": 5000},
    },
    {
        "doc_id": "doc_0017",
        "length_class": "long",
        "seed": 3017,
        "base_file": "net_tcp_wikipedia.txt",
        "base_topic": "NET",
        "base_title": "TCP",
        "old_names": ["TCP", "Transmission Control Protocol"],
        "new_entity": "QUIC",
        "cut": {"mode": "full"},
    },
    {
        "doc_id": "doc_0018",
        "length_class": "long",
        "seed": 3018,
        "base_file": "sec_computer_security_wikipedia.txt",
        "base_topic": "SEC",
        "base_title": "Computer security",
        "old_names": ["Tesla", "connected car", "controller area network"],
        "new_entity": "the Boeing 787 Common Core System",
        "cut": {"mode": "closest", "target": 9000},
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
    raise SystemExit(f"{spec['doc_id']}: unknown cut mode {mode}")


def choose_onset(paragraphs: list[str], doc_id: str) -> int:
    """Latest paragraph index whose word fraction is still inside 0.15-0.80.

    The cap is 0.80, not 0.85, so a slightly shorter rewritten tail still
    finishes at or below 0.85.
    """
    lengths = [len(paragraph.split()) for paragraph in paragraphs]
    total = sum(lengths)
    prefix = 0
    best: int | None = None
    cap = 0.80
    for index in range(len(paragraphs)):
        remaining = len(paragraphs) - index
        if index >= 1 and remaining >= 2:
            relative = prefix / total
            if ONSET_LOW <= relative <= cap:
                best = index
        prefix += lengths[index]
    if best is None:
        raise SystemExit(f"{doc_id}: no onset inside 0.15-0.80 leaves two tail paragraphs")
    return best


def job_path(doc_id: str) -> Path:
    return JOBS_DIR / f"{doc_id}.json"


def load_job(doc_id: str) -> dict:
    return json.loads(job_path(doc_id).read_text(encoding="utf-8"))


def save_job(job: dict) -> None:
    job_path(job["doc_id"]).write_text(
        json.dumps(job, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def prepare_job(spec: dict) -> dict:
    paragraphs = prepare_base(load_paragraphs(spec["base_file"]), spec)
    onset = choose_onset(paragraphs, spec["doc_id"])
    previous = load_job(spec["doc_id"]) if job_path(spec["doc_id"]).exists() else None
    saved = {}
    if previous is not None:
        for item in previous.get("tail", []):
            saved[(item["paragraph"], item["source"])] = item.get("rewrite", "")
    tail = []
    for index in range(onset, len(paragraphs)):
        source = paragraphs[index]
        tail.append(
            {
                "paragraph": index,
                "source": source,
                "rewrite": saved.get((index, source), ""),
            }
        )
    return {
        "doc_id": spec["doc_id"],
        "length_class": spec["length_class"],
        "seed": spec["seed"],
        "base_topic": spec["base_topic"],
        "base_title": spec["base_title"],
        "old_names": spec["old_names"],
        "new_entity": spec["new_entity"],
        "prompt_id": PROMPT_ID,
        "model": MODEL,
        "onset": onset,
        "paragraphs": paragraphs,
        "tail": tail,
    }


def prepare_all() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'doc':<10} {'class':<8} {'words':>7} {'onset':>7} {'tail':>6} {'filled':>7}")
    for spec in SPECS:
        job = prepare_job(spec)
        save_job(job)
        filled = sum(1 for item in job["tail"] if item["rewrite"].strip())
        print(
            f"{job['doc_id']:<10} {job['length_class']:<8} "
            f"{word_count(job['paragraphs']):>7} {job['onset']:>7} "
            f"{len(job['tail']):>6} {filled:>7}"
        )


def final_paragraphs(job: dict) -> list[str]:
    onset = job["onset"]
    paragraphs = list(job["paragraphs"][:onset])
    for item in job["tail"]:
        rewrite = item["rewrite"].strip()
        if not rewrite:
            raise SystemExit(f"{job['doc_id']}: missing rewrite at paragraph {item['paragraph']}")
        paragraphs.append(rewrite)
    return paragraphs


def render(paragraphs: list[str]) -> str:
    return "\n\n".join(paragraphs) + "\n"


def parsed_paragraphs(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]


def make_label(job: dict, paragraphs: list[str]) -> dict:
    onset_idx = job["onset"]
    onset_words = word_count(paragraphs[:onset_idx])
    total = word_count(paragraphs)
    relative = onset_words / total
    return {
        "doc_id": job["doc_id"],
        "length_class": job["length_class"],
        "n_words": total,
        "n_paragraphs": len(paragraphs),
        "n_chunks": total // CHUNK_WORDS,
        "drift": True,
        "drift_type": "entity",
        "onset": {
            "paragraph": onset_idx,
            "word": onset_words,
            "chunk": onset_words // CHUNK_WORDS,
            "relative_position": round(relative, 3),
        },
        "entity_swap": {"from": job["old_names"], "to": job["new_entity"]},
        "base": {
            "topic": job["base_topic"],
            "title": job["base_title"],
            "source_type": "wikipedia",
        },
        "generation": {
            "method": "llm_entity",
            "prompt_id": job["prompt_id"],
            "model": job["model"],
            "seed": job["seed"],
        },
        "validation": {"human_checked": False},
    }


def validate(text: str, label: dict, job: dict) -> None:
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
    if label["drift"] is not True or label["drift_type"] != "entity":
        raise SystemExit(f"{doc_id}: label is not an entity drift document")
    if "distance" in label or "schedule" in label or "transition_end" in label:
        raise SystemExit(f"{doc_id}: entity label must not carry a topic-distance schedule")
    if label["validation"]["human_checked"] is not False:
        raise SystemExit(f"{doc_id}: human_checked must stay false until the swap is read")
    if label["generation"]["prompt_id"] != PROMPT_ID or label["generation"]["model"] != MODEL:
        raise SystemExit(f"{doc_id}: generation record does not match {MODEL} / {PROMPT_ID}")
    if label["generation"]["method"] != "llm_entity":
        raise SystemExit(f"{doc_id}: generation method is not llm_entity")
    swap = label["entity_swap"]
    if swap["from"] != job["old_names"] or swap["to"] != job["new_entity"]:
        raise SystemExit(f"{doc_id}: entity_swap does not match the job")
    if not swap["from"] or not swap["to"]:
        raise SystemExit(f"{doc_id}: entity_swap is empty")
    if any(not item["rewrite"].strip() for item in job["tail"]):
        raise SystemExit(f"{doc_id}: missing rewrite")
    if job["tail"][0]["paragraph"] != onset_idx:
        raise SystemExit(f"{doc_id}: onset is not the first rewritten paragraph")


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
    print(f"{'doc':<10} {'class':<8} {'words':>7} {'onset':>7} {'fraction':>8}")
    for spec in SPECS:
        job = load_job(spec["doc_id"])
        paragraphs = final_paragraphs(job)
        text = render(paragraphs)
        label = make_label(job, paragraphs)
        validate(text, label, job)
        doc_path = DOCS_DIR / f"{spec['doc_id']}.txt"
        label_path = LABELS_DIR / f"{spec['doc_id']}.json"
        doc_path.write_text(text, encoding="utf-8")
        label_path.write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        validate(doc_path.read_text(encoding="utf-8"), json.loads(label_path.read_text(encoding="utf-8")), job)
        built.append(label)
        print(
            f"{label['doc_id']:<10} {label['length_class']:<8} {label['n_words']:>7} "
            f"{label['onset']['paragraph']:>7} {label['onset']['relative_position']:>8.3f}"
        )
    update_manifest(built)
    print(f"\nDocuments: {DOCS_DIR}")
    print(f"Labels:    {LABELS_DIR}")
    print(f"Manifest:  {MANIFEST_PATH}")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    if command == "prepare":
        prepare_all()
    elif command == "assemble":
        assemble_all()
    else:
        raise SystemExit("usage: python src/build_entity.py prepare|assemble")


if __name__ == "__main__":
    main()
