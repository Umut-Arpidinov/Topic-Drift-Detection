"""Clean Wikipedia dumps into prose paragraphs and write a length table.

Reads every .txt file in data/raw/. Originals are left untouched.
Writes cleaned copies to data/clean/ and data/length_table.csv.

Run from the project root:

    python src/prepare_raw.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
TABLE_PATH = ROOT / "data" / "length_table.csv"

STOP_HEADINGS = {
    "references",
    "see also",
    "external links",
    "notes",
    "gallery",
    "further reading",
    "notable scholars",
}

TOPIC_BY_PREFIX = {
    "db": "DB",
    "net": "NET",
    "os": "OS",
    "ml": "ML",
    "sec": "SEC",
}

TITLES = {
    "db_btree": "B-tree",
    "db_postgresql": "PostgreSQL",
    "net_tcp": "TCP",
    "net_dns": "DNS",
    "os_scheduling": "Process scheduling",
    "os_virtual_memory": "Virtual memory",
    "ml_linear_regression": "Linear regression",
    "ml_neural_network": "Neural network",
    "sec_cryptography": "Cryptography",
    "sec_computer_security": "Computer security",
    "sec_dos": "Denial-of-service attack",
}

LIST_ITEM = re.compile(
    r"^(?:[*\u2022]\s+|-\s+|\d+\.\s+|IEN\s*#\d+)",
    re.IGNORECASE,
)
MATH_MARK = re.compile(r"displaystyle|\\(?:begin|end|frac|sum|int|mathrm|left|right|cdot)")


def normalize_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(":").lower())


def ends_sentence(text: str) -> bool:
    core = re.sub(r"[\"'”’)\]]+$", "", text.rstrip())
    return core.endswith((".", "!", "?", ":"))


def is_math(text: str) -> bool:
    if MATH_MARK.search(text):
        return True
    letters = sum(character.isalpha() for character in text)
    return letters <= 1 and not ends_sentence(text)


def is_heading(text: str) -> bool:
    if not text or not text[0].isupper():
        return False
    words = text.split()
    if not 1 <= len(words) <= 8:
        return False
    if ends_sentence(text):
        return False
    return sum(character.isalpha() for character in text) >= 2


def is_list_item(text: str) -> bool:
    return LIST_ITEM.match(text) is not None


def add_piece(buffer: list[str], piece: str) -> None:
    if buffer and piece[:1] in ",.;:)]":
        buffer[-1] = buffer[-1] + piece
    else:
        buffer.append(piece)


def length_class(n_words: int) -> str:
    if 1000 <= n_words <= 2000:
        return "short"
    if 3000 <= n_words <= 6000:
        return "medium"
    if 8000 <= n_words <= 15000:
        return "long"
    if n_words < 1000:
        return "below"
    if n_words > 15000:
        return "above"
    return "gap"


def clean_text(raw: str) -> str:
    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        paragraph = re.sub(r"\s+", " ", " ".join(buffer)).strip()
        buffer.clear()
        if paragraph:
            paragraphs.append(paragraph)

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            if buffer and ends_sentence(buffer[-1]):
                flush()
            continue

        if normalize_heading(stripped) in STOP_HEADINGS:
            flush()
            break

        if is_math(stripped):
            continue

        if is_list_item(stripped):
            flush()
            continue

        if is_heading(stripped):
            flush()
            continue

        add_piece(buffer, stripped)
        if ends_sentence(stripped):
            flush()

    flush()
    return "\n\n".join(paragraphs) + ("\n" if paragraphs else "")


def article_key(path: Path) -> str:
    name = path.stem
    if name.endswith("_wikipedia"):
        name = name[: -len("_wikipedia")]
    return name


def topic_code(key: str) -> str:
    prefix = key.split("_", 1)[0]
    return TOPIC_BY_PREFIX.get(prefix, prefix.upper())


def article_title(key: str) -> str:
    if key in TITLES:
        return TITLES[key]
    rest = key.split("_", 1)[1] if "_" in key else key
    return rest.replace("_", " ").capitalize()


def main() -> None:
    sources = sorted(RAW_DIR.glob("*.txt"))
    if not sources:
        raise SystemExit(f"No .txt files in {RAW_DIR}")

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int]] = []

    for source in sources:
        cleaned = clean_text(source.read_text(encoding="utf-8"))
        destination = CLEAN_DIR / source.name
        destination.write_text(cleaned, encoding="utf-8")

        words = cleaned.split()
        n_words = len(words)
        n_paragraphs = len([block for block in cleaned.split("\n\n") if block.strip()])
        key = article_key(source)
        rows.append(
            {
                "filename": source.name,
                "topic": topic_code(key),
                "title": article_title(key),
                "n_words": n_words,
                "n_paragraphs": n_paragraphs,
                "length_class": length_class(n_words),
            }
        )

    fieldnames = ["filename", "topic", "title", "n_words", "n_paragraphs", "length_class"]
    with TABLE_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'filename':<42} {'topic':<6} {'words':>7} {'paragraphs':>11}  class")
    for row in rows:
        print(
            f"{row['filename']:<42} {row['topic']:<6} {row['n_words']:>7} "
            f"{row['n_paragraphs']:>11}  {row['length_class']}"
        )
    print(f"\nCleaned files: {CLEAN_DIR}")
    print(f"Length table:  {TABLE_PATH}")


if __name__ == "__main__":
    main()
