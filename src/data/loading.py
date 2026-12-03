"""Helpers to locate and read the processed splits."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

from src.utils import read_lines


def split_path(processed_dir, lang: str, split: str) -> Path:
    return Path(processed_dir) / lang / f"{split}.txt"


def iter_split_lines(processed_dir, lang: str, split: str, max_lines: Optional[int] = None) -> Iterator[str]:
    p = split_path(processed_dir, lang, split)
    if not p.is_file():
        raise FileNotFoundError(
            f"Processed split not found: {p}. Run data preparation first "
            "(python -m src.data.prepare_data [--smoke-test]).")
    yield from read_lines(p, max_lines)
