"""Text cleaning for Indic corpora.

Design rules (see README, "Dataset preparation"):
* Native scripts, punctuation, digits and combining marks are PRESERVED.
* ZWJ (U+200D) and ZWNJ (U+200C) are PRESERVED: they change how conjuncts render
  in Indic scripts and are therefore meaningful.
* Runs of whitespace collapse to ONE space (single spaces between words are kept).
* Lines are dropped (never "repaired" with invented text) when they are empty,
  too short/long, contain U+FFFD (decoding damage) or are mostly not in the
  language's script. Drops are counted and reported.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

# Unicode blocks per language (Marathi uses Devanagari like Hindi).
SCRIPT_RANGES = {
    "hi": [(0x0900, 0x097F)],
    "mr": [(0x0900, 0x097F)],
    "ta": [(0x0B80, 0x0BFF)],
    "bn": [(0x0980, 0x09FF)],
}
KEEP_FORMAT_CHARS = {"\u200c", "\u200d"}  # ZWNJ, ZWJ
_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[।॥.?!])\s+")


@dataclass
class CleaningConfig:
    unicode_normalization: Optional[str] = "NFC"  # "NFC", "NFKC" or None
    min_chars: int = 5
    max_chars: int = 1000
    min_script_ratio: float = 0.6

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "CleaningConfig":
        d = dict(d or {})
        norm = d.get("unicode_normalization", "NFC")
        if isinstance(norm, str) and norm.lower() == "none":
            norm = None
        d["unicode_normalization"] = norm
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def split_sentences(text: str) -> List[str]:
    """Rule-based sentence splitter (after danda, full stop, ? or !)."""
    return [s for s in _SENT_RE.split(text) if s.strip()]


def script_ratio(text: str, lang: str) -> float:
    """Fraction of letters/marks in `text` that fall in the language's Unicode block."""
    ranges = SCRIPT_RANGES[lang]
    total = in_script = 0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M"):
            total += 1
            cp = ord(ch)
            if any(lo <= cp <= hi for lo, hi in ranges):
                in_script += 1
    return in_script / total if total else 0.0


def clean_line(text: str, lang: str, cfg: CleaningConfig) -> Tuple[Optional[str], Optional[str]]:
    """Clean one line. Returns (cleaned_text, None) or (None, reason_for_dropping)."""
    if text is None:
        return None, "empty"
    if "\ufffd" in text:
        return None, "replacement_char"
    if cfg.unicode_normalization:
        text = unicodedata.normalize(cfg.unicode_normalization, text)
    # remove control chars and invisible format chars (BOM, ZWSP, LRM...) except ZWJ/ZWNJ
    text = "".join(
        ch for ch in text
        if ch.isspace()
        or (unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn") or ch in KEEP_FORMAT_CHARS)
    )
    text = _WS_RE.sub(" ", text).strip()
    if not text:
        return None, "empty"
    if len(text) < cfg.min_chars:
        return None, "too_short"
    if len(text) > cfg.max_chars:
        return None, "too_long"
    if script_ratio(text, lang) < cfg.min_script_ratio:
        return None, "wrong_script"
    return text, None


def clean_corpus(lines: Iterable[str], lang: str, cfg: CleaningConfig) -> Tuple[List[str], dict]:
    """Clean + exact-deduplicate lines (first occurrence wins, order preserved)."""
    dropped: Counter = Counter()
    seen = set()
    out: List[str] = []
    n_in = 0
    for raw in lines:
        n_in += 1
        cleaned, reason = clean_line(raw, lang, cfg)
        if cleaned is None:
            dropped[reason] += 1
            continue
        if cleaned in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(cleaned)
        out.append(cleaned)
    stats = {"lines_in": n_in, "lines_kept": len(out), "dropped": dict(dropped)}
    return out, stats
