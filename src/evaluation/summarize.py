"""Build summary_report.md: best tokenizer per metric and language, from measured data only."""
from __future__ import annotations

import math
from pathlib import Path
from typing import List

import pandas as pd

from src.config import LANGUAGE_NAMES

# metric -> (column, lower_is_better, label)
BEST_METRICS = [
    ("tokens_per_word", True, "Tokens per word (lower = less fragmentation)"),
    ("tokens_per_sentence", True, "Tokens per sentence (lower = shorter sequences)"),
    ("chars_per_token", False, "Characters per token (higher = denser tokens)"),
    ("multi_token_word_pct", True, "% words split into >=2 tokens (lower = fewer split words)"),
]
REL_TOL = 1e-9


def best_tokenizers(df: pd.DataFrame, column: str, lower_is_better: bool):
    """Return (list_of_best_tokenizers, best_value). NaNs are ignored; ties return all winners."""
    d = df[["tokenizer", column]].dropna()
    if d.empty:
        return [], math.nan
    target = d[column].min() if lower_is_better else d[column].max()
    winners = d[[math.isclose(v, target, rel_tol=REL_TOL, abs_tol=1e-12) for v in d[column]]]["tokenizer"].tolist()
    return winners, float(target)


def write_summary_report(results_dir: Path, by_lang: pd.DataFrame, pooled: pd.DataFrame, status: List[dict]) -> Path:
    L: List[str] = ["# Tokenizer evaluation summary", ""]
    if by_lang["is_standin"].any():
        L += ["> **WARNING - SMOKE TEST.** This run includes an offline *stand-in* tokenizer and/or a tiny sample "
              "corpus. These numbers only show that the pipeline works. They are **not research findings** and "
              "say nothing about GPT-2, Llama or Qwen.", ""]
    n_sent = by_lang.groupby("language")["n_sentences"].first().to_dict()
    n_words = by_lang.groupby("language")["n_words"].first().to_dict()
    L += ["## Evaluation data", "", "| Language | Test sentences | Test words |", "|---|---:|---:|"]
    for lang in sorted(n_sent):
        L.append(f"| {LANGUAGE_NAMES.get(lang, lang)} ({lang}) | {n_sent[lang]} | {n_words[lang]} |")
    L.append("")
    failed = [s for s in status if s["status"] != "OK"]
    if failed:
        L += ["## Tokenizers that could NOT be evaluated", ""]
        L += [f"- `{s['tokenizer']}` ({s['checkpoint']}): {s['detail']}" for s in failed] + [""]

    L += ["## Best tokenizer per metric and language", "",
          "Ties are listed together; missing (unavailable) values are ignored. Tokenizers have different "
          "vocabulary sizes, so a larger vocabulary will often win on token counts. Compare like with like "
          "before drawing conclusions.", ""]
    langs = sorted(by_lang["language"].unique())
    for col, lower, label in BEST_METRICS:
        L += [f"### {label}", "", "| Language | Best | Value |", "|---|---|---:|"]
        for lang in langs:
            winners, val = best_tokenizers(by_lang[by_lang["language"] == lang], col, lower)
            if not winners:
                L.append(f"| {lang} | *unavailable* | - |")
            else:
                tie = " (tie)" if len(winners) > 1 else ""
                L.append(f"| {lang} | {', '.join(f'`{w}`' for w in winners)}{tie} | {val:.4f} |")
        L.append("")
    L += ["### Pooled over all languages (tokens per word)", "", "| Rank | Tokenizer | Pooled tokens/word | Macro tokens/word |",
          "|---:|---|---:|---:|"]
    for i, (_, r) in enumerate(pooled.sort_values("pooled_tokens_per_word").iterrows(), 1):
        L.append(f"| {i} | `{r['tokenizer']}` | {r['pooled_tokens_per_word']:.4f} | {r['macro_tokens_per_word']:.4f} |")
    L += ["", "## How to read this", "",
          "* **Token-count reduction**, **word fragmentation** and **language-model quality** are three different things. "
          "Fewer tokens does not by itself mean better understanding, accuracy or faster useful inference.",
          "* Tokens per word is only a proxy: it depends on vocabulary size, normalisation, the corpus and the script, "
          "and it ignores whether the pieces are linguistically meaningful.",
          "* A custom tokenizer cannot replace a pretrained LLM's tokenizer without changing the model's embedding "
          "matrix and output layer (i.e. retraining/adapting the model).", ""]
    path = Path(results_dir) / "summary_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
