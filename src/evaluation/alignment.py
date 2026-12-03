"""Word <-> token alignment from character (or byte) offsets.

A *word* is a whitespace-separated chunk (identical to ``str.split()``).
A token "belongs to" a word when its offset span overlaps the word's span.
A word is *split* when two or more non-empty tokens overlap it.

Works in any consistent coordinate system (characters for Hugging Face fast
tokenizers, UTF-8 bytes for SentencePiece).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

Span = Tuple[int, int]


def word_spans(text: str) -> List[Span]:
    """Character spans [start, end) of whitespace-separated words (matches str.split())."""
    spans: List[Span] = []
    start = None
    for i, ch in enumerate(text):
        if ch.isspace():
            if start is not None:
                spans.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        spans.append((start, len(text)))
    return spans


def char_spans_to_byte_spans(text: str, spans: Sequence[Span]) -> List[Span]:
    """Convert character spans to UTF-8 byte spans (needed for SentencePiece offsets)."""
    cum = [0]
    for ch in text:
        cum.append(cum[-1] + len(ch.encode("utf-8")))
    return [(cum[s], cum[e]) for s, e in spans]


def offsets_valid(offsets: Sequence[Span], limit: int) -> bool:
    """Sanity check: every span is inside [0, limit], start<=end, starts non-decreasing."""
    prev = 0
    for s, e in offsets:
        if s is None or e is None or s < 0 or e > limit or s > e or s < prev:
            return False
        prev = s
    return True


def count_multi_token_words(spans: Sequence[Span], offsets: Sequence[Span]) -> int:
    """Number of words overlapped by >= 2 non-empty tokens (offsets must be valid)."""
    n_tok = len(offsets)
    j = 0
    multi = 0
    for ws, we in spans:
        while j < n_tok and offsets[j][1] <= ws:  # token ends before this word starts
            j += 1
        count = 0
        k = j
        while k < n_tok and offsets[k][0] < we:
            s, e = offsets[k]
            if e > s and e > ws:
                count += 1
                if count >= 2:
                    break
            k += 1
        if count >= 2:
            multi += 1
    return multi
