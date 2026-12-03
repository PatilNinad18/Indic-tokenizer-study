"""Metric definitions (all documented in README, "Metrics")."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from src.tokenizers.registry import BatchAnalysis
from src.utils import count_words

NAN = float("nan")


def safe_div(a: float, b: float) -> float:
    return a / b if b else NAN


def token_reduction_percent(baseline_tokens: float, custom_tokens: float) -> float:
    """100 * (baseline_tokens - custom_tokens) / baseline_tokens  (NaN if baseline is 0).

    Positive = the compared tokenizer needs FEWER tokens than the baseline.
    """
    if baseline_tokens is None or custom_tokens is None or not baseline_tokens:
        return NAN
    return 100.0 * (baseline_tokens - custom_tokens) / baseline_tokens


@dataclass
class Accumulator:
    """Streaming accumulator: feed batches, then call finalize() (memory-efficient)."""
    min_alignment_coverage: float = 0.99
    n_sentences: int = 0
    n_words: int = 0
    n_chars: int = 0          # Unicode code points (len(str)), spaces included
    n_tokens: int = 0
    n_unk: int = 0
    unk_available: bool = True
    alignment_supported: bool = False
    aligned_words: int = 0    # words in sentences with reliable alignment
    multi_words: int = 0
    sentence_tokens: List[int] = field(default_factory=list)

    def add_batch(self, texts: Sequence[str], analysis: BatchAnalysis) -> None:
        if len(texts) != len(analysis.token_counts):
            raise ValueError("Adapter returned a different number of encodings than inputs.")
        for i, text in enumerate(texts):
            n_tok = analysis.token_counts[i]
            self.n_sentences += 1
            self.n_words += count_words(text)
            self.n_chars += len(text)
            self.n_tokens += n_tok
            self.sentence_tokens.append(n_tok)
            if analysis.unk_counts is None:
                self.unk_available = False
            else:
                self.n_unk += analysis.unk_counts[i]
            if analysis.word_fragmentation is not None:
                self.alignment_supported = True
                fr = analysis.word_fragmentation[i]
                if fr is not None:
                    self.aligned_words += fr[0]
                    self.multi_words += fr[1]

    def finalize(self) -> dict:
        st = np.asarray(self.sentence_tokens, dtype=float)
        coverage = safe_div(self.aligned_words, self.n_words) if self.alignment_supported else NAN
        multi_pct = (100.0 * self.multi_words / self.aligned_words
                     if self.alignment_supported and self.aligned_words
                     and coverage >= self.min_alignment_coverage else NAN)
        return {
            "n_sentences": self.n_sentences, "n_words": self.n_words, "n_chars": self.n_chars,
            "n_tokens": self.n_tokens,
            "tokens_per_word": safe_div(self.n_tokens, self.n_words),
            "tokens_per_sentence": safe_div(self.n_tokens, self.n_sentences),
            "chars_per_token": safe_div(self.n_chars, self.n_tokens),
            "median_tokens_per_sentence": float(np.median(st)) if st.size else NAN,
            "p95_tokens_per_sentence": float(np.percentile(st, 95)) if st.size else NAN,
            "multi_token_word_pct": multi_pct,
            "alignment_coverage": coverage,
            "unk_tokens": self.n_unk if self.unk_available else NAN,
            "multi_words": self.multi_words if self.alignment_supported else NAN,
            "aligned_words": self.aligned_words if self.alignment_supported else NAN,
        }
