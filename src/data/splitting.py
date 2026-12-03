"""Deterministic, leakage-resistant train/validation/test splitting.

Lines are grouped by a *near-duplicate key* (case/punctuation/space-insensitive).
Groups are ordered by a seeded SHA-256 hash and handed out to test, then
validation, then train until each quota is met. Consequences:
* same input + same seed -> identical splits on every machine;
* exact AND near-duplicate lines always land in the SAME split (no leakage);
* the order inside each split is pseudo-random, so "first N lines" is a fair sample.
"""
from __future__ import annotations

import hashlib
import unicodedata
from collections import OrderedDict
from typing import Dict, List

SPLITS = ("train", "validation", "test")
MIN_LINES_TO_SPLIT = 10


def dedupe_key(text: str) -> str:
    """Normalise a line for near-duplicate detection (drops punctuation/symbols/spaces)."""
    t = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in t if not ch.isspace() and unicodedata.category(ch)[0] not in ("P", "S"))


def _hash(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}\x00{key}".encode("utf-8")).hexdigest()


def split_lines(lines: List[str], ratios: Dict[str, float], seed: int = 42) -> Dict[str, List[str]]:
    """Split `lines` into train/validation/test according to `ratios`."""
    if set(ratios) != set(SPLITS):
        raise ValueError(f"ratios must have keys {SPLITS}, got {sorted(ratios)}")
    if any(v < 0 for v in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must be >= 0 and sum to 1, got {ratios}")
    if len(lines) < MIN_LINES_TO_SPLIT:
        raise ValueError(
            f"Only {len(lines)} usable lines; need at least {MIN_LINES_TO_SPLIT} to create "
            "train/validation/test splits. Provide more data.")

    groups: "OrderedDict[str, List[str]]" = OrderedDict()
    for line in lines:
        groups.setdefault(dedupe_key(line), []).append(line)
    ordered_keys = sorted(groups, key=lambda k: _hash(seed, k))

    n = len(lines)
    quota = {s: (max(1, round(n * ratios[s])) if ratios[s] > 0 else 0) for s in ("test", "validation")}
    out: Dict[str, List[str]] = {s: [] for s in SPLITS}
    for key in ordered_keys:
        for s in ("test", "validation"):
            if len(out[s]) < quota[s]:
                out[s].extend(groups[key])
                break
        else:
            out["train"].extend(groups[key])
    return out


def assert_no_overlap(splits: Dict[str, List[str]]) -> None:
    """Raise AssertionError if any (near-)duplicate appears in two different splits."""
    owner: Dict[str, str] = {}
    for name, lines in splits.items():
        for line in lines:
            k = dedupe_key(line)
            if k in owner and owner[k] != name:
                raise AssertionError(f"Overlap between '{owner[k]}' and '{name}': {line!r}")
            owner[k] = name
