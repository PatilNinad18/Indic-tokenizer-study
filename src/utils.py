"""Small shared helpers (paths, hashing, JSON, word counting)."""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Iterator, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def get_logger(name: str) -> logging.Logger:
    """Console logger with a simple format (configured once)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S", stream=sys.stderr)
    return logging.getLogger(name)


def resolve_path(p) -> Path:
    """Resolve a path relative to the repository root (absolute paths unchanged)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_lines(path, max_lines: Optional[int] = None) -> Iterator[str]:
    """Yield lines of a UTF-8 file without the trailing newline.

    Raises FileNotFoundError with a helpful message if the file is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Text file not found: {path}")
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            if max_lines is not None and n >= max_lines:
                return
            yield line.rstrip("\r\n")
            n += 1


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_words(text: str) -> int:
    """THE project-wide word definition: whitespace-separated chunks (str.split())."""
    return len(text.split())
