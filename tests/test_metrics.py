import math

import numpy as np
import pytest

from src.evaluation.alignment import (char_spans_to_byte_spans, count_multi_token_words, offsets_valid, word_spans)
from src.evaluation.metrics import Accumulator, token_reduction_percent
from src.evaluation.summarize import best_tokenizers
from src.tokenizers.registry import BatchAnalysis
from src.utils import count_words
import pandas as pd


def test_reduction_formula():
    assert token_reduction_percent(200, 150) == 25.0
    assert token_reduction_percent(100, 120) == -20.0
    assert token_reduction_percent(100, 100) == 0.0
    assert math.isnan(token_reduction_percent(0, 10))


@pytest.mark.parametrize("text", ["", "a", "  a  b ", "आज  मौसम\tअच्छा\u00a0है\n", "x\u2003y\u3000z"])
def test_word_spans_match_str_split(text):
    spans = word_spans(text)
    assert [text[s:e] for s, e in spans] == text.split()
    assert len(spans) == count_words(text)


def test_multi_token_alignment():
    text = "abc de f"
    spans = word_spans(text)  # (0,3) (4,6) (7,8)
    # tokens: "ab" "c" "▁de" (incl. space) "▁f"
    offs = [(0, 2), (2, 3), (3, 6), (6, 8)]
    assert count_multi_token_words(spans, offs) == 1            # only "abc" is split
    assert count_multi_token_words(spans, [(0, 0), (0, 3), (3, 6), (6, 8)]) == 0  # empty token ignored
    assert count_multi_token_words(spans, [(0, 8)]) == 0         # one token spanning all words


def test_offsets_valid():
    assert offsets_valid([(0, 1), (1, 3)], 3)
    assert not offsets_valid([(2, 3), (0, 1)], 3)   # start goes backwards
    assert not offsets_valid([(0, 5)], 3)           # outside text
    assert not offsets_valid([(None, 1)], 3)


def test_byte_span_conversion():
    t = "आज है"
    (a, b), (c, d) = char_spans_to_byte_spans(t, word_spans(t))
    assert t.encode()[a:b].decode() == "आज" and t.encode()[c:d].decode() == "है"


def test_accumulator_values():
    texts = ["aa bb", "cc"]
    acc = Accumulator()
    acc.add_batch(texts, BatchAnalysis([4, 1], [0, 0], [(2, 1), (1, 0)]))
    r = acc.finalize()
    assert r["n_sentences"] == 2 and r["n_words"] == 3 and r["n_chars"] == 7 and r["n_tokens"] == 5
    assert r["tokens_per_word"] == pytest.approx(5 / 3)
    assert r["tokens_per_sentence"] == 2.5
    assert r["chars_per_token"] == pytest.approx(7 / 5)
    assert r["median_tokens_per_sentence"] == 2.5
    assert r["multi_token_word_pct"] == pytest.approx(100 / 3)
    assert r["alignment_coverage"] == 1.0


def test_p95_matches_numpy():
    counts = list(range(1, 101))
    acc = Accumulator()
    texts = ["w"] * 100
    acc.add_batch(texts, BatchAnalysis(counts))
    assert acc.finalize()["p95_tokens_per_sentence"] == pytest.approx(np.percentile(counts, 95))


def test_missing_alignment_is_nan_not_invented():
    acc = Accumulator()
    acc.add_batch(["aa bb"], BatchAnalysis([3]))  # no offsets, no unk info
    r = acc.finalize()
    assert math.isnan(r["multi_token_word_pct"]) and math.isnan(r["alignment_coverage"])
    assert math.isnan(r["unk_tokens"])


def test_low_alignment_coverage_makes_metric_unavailable():
    acc = Accumulator(min_alignment_coverage=0.99)
    acc.add_batch(["aa bb", "cc dd"], BatchAnalysis([2, 2], None, [(2, 1), None]))  # 2 of 4 words aligned
    r = acc.finalize()
    assert r["alignment_coverage"] == 0.5 and math.isnan(r["multi_token_word_pct"])


def test_empty_accumulator_no_crash():
    r = Accumulator().finalize()
    assert r["n_tokens"] == 0 and math.isnan(r["tokens_per_word"])


def test_batch_length_mismatch_raises():
    with pytest.raises(ValueError):
        Accumulator().add_batch(["a", "b"], BatchAnalysis([1]))


def test_best_tokenizer_ties_and_nan():
    df = pd.DataFrame({"tokenizer": ["a", "b", "c", "d"], "v": [1.0, 1.0, 2.0, float("nan")]})
    assert best_tokenizers(df, "v", True) == (["a", "b"], 1.0)
    assert best_tokenizers(df, "v", False) == (["c"], 2.0)
    assert best_tokenizers(df.assign(v=float("nan")), "v", True)[0] == []
