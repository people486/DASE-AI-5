"""Validated readers and conservative social-media text cleaning."""
from __future__ import annotations

import csv
import html
from pathlib import Path
import re

LABELS = ["negative", "neutral", "positive"]


def read_rows(path: str | Path) -> list[dict[str, str]]:
    """Read the teacher's guid,tag CSV without changing the original order."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["guid", "tag"]:
            raise ValueError(f"{path}: expected the header guid,tag")
        rows = []
        seen = set()
        for number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}:{number}: malformed CSV row")
            guid, tag = row["guid"].strip(), row["tag"].strip()
            if not re.fullmatch(r"[0-9]+", guid):
                raise ValueError(f"{path}:{number}: unsafe or invalid guid {guid!r}")
            if guid in seen:
                raise ValueError(f"{path}:{number}: duplicate guid {guid}")
            if tag not in LABELS + ["null"]:
                raise ValueError(f"{path}:{number}: unknown label {tag!r}")
            seen.add(guid)
            rows.append({"guid": guid, "tag": tag})
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    return rows


def read_text_with_encoding(path: str | Path) -> tuple[str, str]:
    """Decode strictly; report the fallback rather than silently dropping bytes."""
    raw = Path(path).read_bytes()
    for encoding in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 must decode every byte")


def read_text(path: str | Path) -> str:
    return read_text_with_encoding(path)[0]


def clean_text(text: str) -> str:
    """Remove volatile links/usernames, keeping hashtag words and emoji."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\w)@[\w_]+", " ", text)
    text = re.sub(r"#(?=\w)", "", text)
    return " ".join(text.split())
