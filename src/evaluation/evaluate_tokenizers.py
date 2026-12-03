"""Step 3: evaluate existing + custom tokenizers on the SAME held-out test lines.

    python -m src.evaluation.evaluate_tokenizers --smoke-test
    python -m src.evaluation.evaluate_tokenizers --max-samples 5000 --batch-size 128

Writes into <results_dir>/ :
  metrics_by_tokenizer_language.csv   raw per (tokenizer, language) metrics
  metrics_by_tokenizer.csv            pooled + macro-averaged per tokenizer
  token_reduction_vs_baseline.csv     token_reduction_percent vs each baseline
  vocab_size_comparison.csv           custom tokenizers: vocab size vs metrics
  multilingual_vs_specific.csv        multilingual vs language-specific models
  tokenizer_status.csv                which tokenizers loaded / failed (and why)
  run_metadata.json                   config snapshot, versions, test-set hashes
  summary_report.md                   best tokenizer per metric/language
"""
from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

from src.config import add_common_args, config_from_args, dir_of
from src.data.loading import iter_split_lines, split_path
from src.evaluation.metrics import Accumulator, token_reduction_percent
from src.tokenizers.registry import SPMAdapter, TokenizerAdapter, build_adapter
from src.utils import get_logger, read_json, sha256_file, write_json

log = get_logger("evaluate")

METRIC_COLUMNS = ["n_sentences", "n_words", "n_chars", "n_tokens", "tokens_per_word",
                  "tokens_per_sentence", "chars_per_token", "median_tokens_per_sentence",
                  "p95_tokens_per_sentence", "multi_token_word_pct", "alignment_coverage",
                  "unk_tokens", "multi_words", "aligned_words"]


def batched(it: Iterator[str], size: int) -> Iterator[List[str]]:
    batch: List[str] = []
    for x in it:
        batch.append(x)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def evaluate_one(adapter: TokenizerAdapter, processed_dir, lang: str, split: str,
                 max_samples: Optional[int], batch_size: int, min_cov: float) -> dict:
    acc = Accumulator(min_alignment_coverage=min_cov)
    for batch in batched(iter_split_lines(processed_dir, lang, split, max_samples), batch_size):
        acc.add_batch(batch, adapter.analyze_batch(batch))
    if acc.n_sentences == 0:
        raise ValueError(f"No evaluation lines for language '{lang}' (split '{split}'); the file is empty.")
    return acc.finalize()


def discover_custom_models(models_dir: Path) -> List[dict]:
    """Find models written by train_sentencepiece (via training_metadata.json)."""
    found = []
    if models_dir.is_dir():
        for meta_path in sorted(models_dir.glob("*/training_metadata.json")):
            meta = read_json(meta_path)
            if meta.get("kind") == "sentencepiece":
                found.append(meta)
    return found


def family_name(meta: dict) -> str:
    """Display name: 'spm_multi_v16000' or 'spm_lang_v16000' (one model per language)."""
    if meta["scope"] == "multilingual":
        return f"spm_multi_v{meta['requested_vocab_size']}"
    return f"spm_lang_v{meta['requested_vocab_size']}"


def run_evaluation(cfg: dict, max_samples: Optional[int] = None, batch_size: Optional[int] = None,
                   skip_pretrained: bool = False, output: Optional[Path] = None,
                   models_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    ecfg = cfg["evaluation"]
    processed = dir_of(cfg, "processed_dir")
    results_dir = Path(output) if output else dir_of(cfg, "results_dir")
    models_dir = Path(models_dir) if models_dir else dir_of(cfg, "models_dir")
    split = ecfg.get("split", "test")
    max_samples = max_samples if max_samples is not None else ecfg.get("max_samples")
    batch_size = batch_size or ecfg.get("batch_size", 256)
    min_cov = ecfg.get("min_alignment_coverage", 0.99)
    langs = cfg["languages"]

    for lang in langs:  # fail early and clearly
        p = split_path(processed, lang, split)
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. Run data preparation first (python -m src.data.prepare_data).")

    rows, status = [], []

    def record(name, family, kind, role, standin, vocab, lang, metrics, model_id):
        rows.append({"tokenizer": family, "model_id": model_id, "kind": kind, "role": role,
                     "is_standin": standin, "vocab_size": vocab, "language": lang, "split": split,
                     **metrics})

    # ---- existing (pretrained) tokenizers -------------------------------------------------
    if not skip_pretrained:
        for entry in ecfg.get("tokenizers", []):
            name = entry["name"]
            try:
                adapter = build_adapter(entry)
            except Exception as e:  # network / access / missing checkpoint
                msg = f"{type(e).__name__}: {str(e)[:300]}"
                log.error("Could not load tokenizer '%s' (%s): %s", name, entry.get("checkpoint"), msg)
                status.append({"tokenizer": name, "checkpoint": entry.get("checkpoint"), "status": "FAILED",
                               "detail": msg})
                continue
            for lang in langs:
                m = evaluate_one(adapter, processed, lang, split, max_samples, batch_size, min_cov)
                record(name, name, "standin" if entry.get("standin") else "pretrained",
                       entry.get("role", "baseline"), bool(entry.get("standin")), adapter.vocab_size,
                       lang, m, name)
            status.append({"tokenizer": name, "checkpoint": entry.get("checkpoint"), "status": "OK",
                           "detail": f"vocab={adapter.vocab_size}; alignment={'yes' if adapter.alignment_supported else 'no'}"})
            log.info("Evaluated %s", name)

    # ---- custom SentencePiece models ------------------------------------------------------
    for meta in discover_custom_models(models_dir):
        fam = family_name(meta)
        try:
            adapter = SPMAdapter(meta["name"], meta["model_file"])
        except Exception as e:
            status.append({"tokenizer": meta["name"], "checkpoint": meta["model_file"], "status": "FAILED",
                           "detail": str(e)[:300]})
            continue
        # a language-specific model is evaluated ONLY on its own language
        eval_langs = [l for l in langs if meta["scope"] == "multilingual" or l == meta["language"]]
        for lang in eval_langs:
            m = evaluate_one(adapter, processed, lang, split, max_samples, batch_size, min_cov)
            record(meta["name"], fam, "custom_" + meta["scope"], "custom", False, adapter.vocab_size,
                   lang, m, meta["name"])
        status.append({"tokenizer": meta["name"], "checkpoint": meta["model_file"], "status": "OK",
                       "detail": f"vocab={adapter.vocab_size}"})
        log.info("Evaluated %s", meta["name"])

    if not rows:
        raise RuntimeError(
            "No tokenizer could be evaluated. See tokenizer_status.csv details:\n" +
            "\n".join(f"  {s['tokenizer']}: {s['detail']}" for s in status))

    by_lang = pd.DataFrame(rows)
    # sanity: every tokenizer must have seen exactly the same words per language
    chk = by_lang.groupby("language")[["n_sentences", "n_words", "n_chars"]].nunique()
    if (chk > 1).any().any():
        raise AssertionError(f"Tokenizers were evaluated on different data:\n{chk}")

    pooled = build_pooled(by_lang)
    reduction = build_reduction(by_lang)
    vocab_cmp = by_lang[by_lang["kind"].str.startswith("custom")][
        ["tokenizer", "kind", "vocab_size", "language", "tokens_per_word", "tokens_per_sentence",
         "chars_per_token", "multi_token_word_pct", "unk_tokens"]].copy()
    ml_vs_sp = build_ml_vs_specific(by_lang)

    results_dir.mkdir(parents=True, exist_ok=True)
    out = {"metrics_by_tokenizer_language": by_lang, "metrics_by_tokenizer": pooled,
           "token_reduction_vs_baseline": reduction, "vocab_size_comparison": vocab_cmp,
           "multilingual_vs_specific": ml_vs_sp, "tokenizer_status": pd.DataFrame(status)}
    for name, df in out.items():
        df.to_csv(results_dir / f"{name}.csv", index=False, encoding="utf-8")

    test_hashes = {l: sha256_file(split_path(processed, l, split)) for l in langs}
    write_json(results_dir / "run_metadata.json", {
        "config_file": cfg.get("_config_path"), "seed": cfg["seed"], "split": split,
        "max_samples": max_samples, "batch_size": batch_size, "languages": langs,
        "test_file_sha256": test_hashes, "python": sys.version, "platform": platform.platform(),
        "versions": _versions(), "word_definition": "whitespace-separated chunks (str.split())",
        "special_tokens": "excluded from all counts (add_special_tokens=False)",
        "contains_standin_tokenizers": bool(by_lang["is_standin"].any()),
        "tokenizer_registry": ecfg.get("tokenizers"),
    })
    from src.evaluation.summarize import write_summary_report
    write_summary_report(results_dir, by_lang, pooled, status)
    return out


def _versions() -> dict:
    import sentencepiece, transformers, tokenizers
    return {"sentencepiece": sentencepiece.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def build_pooled(by_lang: pd.DataFrame) -> pd.DataFrame:
    """Per-tokenizer summary over languages: pooled ratios + macro averages."""
    recs = []
    for tok, g in by_lang.groupby("tokenizer", sort=False):
        s = g[["n_sentences", "n_words", "n_chars", "n_tokens"]].sum()
        multi = (np.nan if g["multi_token_word_pct"].isna().any()
                 else 100.0 * g["multi_words"].sum() / g["aligned_words"].sum())
        recs.append({
            "tokenizer": tok, "kind": g["kind"].iloc[0], "role": g["role"].iloc[0],
            "is_standin": bool(g["is_standin"].iloc[0]), "n_languages": g["language"].nunique(),
            "vocab_size": g["vocab_size"].iloc[0] if g["vocab_size"].nunique() == 1 else np.nan,
            "n_sentences": int(s["n_sentences"]), "n_words": int(s["n_words"]), "n_tokens": int(s["n_tokens"]),
            "pooled_tokens_per_word": s["n_tokens"] / s["n_words"],
            "pooled_tokens_per_sentence": s["n_tokens"] / s["n_sentences"],
            "pooled_chars_per_token": s["n_chars"] / s["n_tokens"],
            "macro_tokens_per_word": g["tokens_per_word"].mean(),
            "macro_chars_per_token": g["chars_per_token"].mean(),
            "pooled_multi_token_word_pct": multi,
        })
    return pd.DataFrame(recs)


def build_reduction(by_lang: pd.DataFrame) -> pd.DataFrame:
    """token_reduction_percent of every tokenizer relative to every baseline (per language + ALL)."""
    recs = []
    baselines = sorted(by_lang.loc[by_lang["role"] == "baseline", "tokenizer"].unique())
    cols = ["tokenizer", "language", "n_tokens"]
    for b in baselines:
        for lang, gl in by_lang.groupby("language"):
            base = gl.loc[gl["tokenizer"] == b, "n_tokens"]
            if base.empty:
                continue
            for _, r in gl[gl["tokenizer"] != b].iterrows():
                recs.append({"baseline": b, "tokenizer": r["tokenizer"], "language": lang,
                             "baseline_tokens": int(base.iloc[0]), "tokens": int(r["n_tokens"]),
                             "token_reduction_percent": token_reduction_percent(base.iloc[0], r["n_tokens"])})
        # pooled over all languages, only for tokenizers covering the same languages as the baseline
        bl = by_lang[by_lang["tokenizer"] == b]
        for tok, g in by_lang[by_lang["tokenizer"] != b].groupby("tokenizer"):
            if set(g["language"]) == set(bl["language"]):
                recs.append({"baseline": b, "tokenizer": tok, "language": "ALL",
                             "baseline_tokens": int(bl["n_tokens"].sum()), "tokens": int(g["n_tokens"].sum()),
                             "token_reduction_percent": token_reduction_percent(bl["n_tokens"].sum(), g["n_tokens"].sum())})
    return pd.DataFrame(recs, columns=["baseline", "tokenizer", "language", "baseline_tokens", "tokens",
                                       "token_reduction_percent"])


def build_ml_vs_specific(by_lang: pd.DataFrame) -> pd.DataFrame:
    m = by_lang[by_lang["kind"] == "custom_multilingual"][["vocab_size", "language", "tokens_per_word", "n_tokens"]]
    s = by_lang[by_lang["kind"] == "custom_language_specific"][["vocab_size", "language", "tokens_per_word", "n_tokens"]]
    if m.empty or s.empty:
        return pd.DataFrame(columns=["language", "multi_vocab_size", "specific_vocab_size", "multi_tokens_per_word",
                                     "specific_tokens_per_word", "specific_minus_multi_tpw"])
    # Vocabulary sizes of the two groups may differ, so compare by rank within each group.
    recs = []
    for lang in sorted(set(m["language"]) & set(s["language"])):
        ml = m[m["language"] == lang].sort_values("vocab_size").reset_index(drop=True)
        sl = s[s["language"] == lang].sort_values("vocab_size").reset_index(drop=True)
        for i in range(min(len(ml), len(sl))):
            recs.append({"language": lang, "multi_vocab_size": int(ml.loc[i, "vocab_size"]),
                         "specific_vocab_size": int(sl.loc[i, "vocab_size"]),
                         "multi_tokens_per_word": ml.loc[i, "tokens_per_word"],
                         "specific_tokens_per_word": sl.loc[i, "tokens_per_word"],
                         "specific_minus_multi_tpw": sl.loc[i, "tokens_per_word"] - ml.loc[i, "tokens_per_word"]})
    return pd.DataFrame(recs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--skip-pretrained", action="store_true", help="evaluate only custom tokenizers")
    p.add_argument("--models-dir", default=None, help="directory with trained custom models")
    return p


def main(argv=None) -> Dict[str, pd.DataFrame]:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    res = run_evaluation(cfg, args.max_samples, args.batch_size, args.skip_pretrained,
                         Path(args.output) if args.output else None,
                         Path(args.models_dir) if args.models_dir else None)
    d = res["metrics_by_tokenizer_language"]
    print(d[["tokenizer", "language", "n_tokens", "tokens_per_word", "chars_per_token"]].round(3).to_string(index=False))
    failed = res["tokenizer_status"].query("status == 'FAILED'") if len(res["tokenizer_status"]) else []
    if len(failed):
        print("\nWARNING: some tokenizers could not be loaded (see tokenizer_status.csv):")
        print(failed[["tokenizer", "detail"]].to_string(index=False))
    return res


if __name__ == "__main__":
    main()
