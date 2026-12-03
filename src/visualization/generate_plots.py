"""Step 4: draw the six comparison plots from the CSV files (no numbers are hard-coded).

    python -m src.visualization.generate_plots --smoke-test
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LANGUAGE_NAMES, add_common_args, config_from_args, dir_of
from src.utils import get_logger, resolve_path

log = get_logger("plots")
DPI = 150


def _lang_label(l: str) -> str:
    return f"{LANGUAGE_NAMES.get(l, l)} ({l})"


def _tok_order(df: pd.DataFrame) -> List[str]:
    """Pretrained/stand-in first, then custom by kind and vocab size."""
    rank = {"pretrained": 0, "standin": 0, "custom_multilingual": 1, "custom_language_specific": 2}
    u = df.drop_duplicates("tokenizer").copy()
    u["r"] = u["kind"].map(rank).fillna(3)
    return u.sort_values(["r", "vocab_size", "tokenizer"])["tokenizer"].tolist()


def _suffix(df: pd.DataFrame) -> str:
    return "  [SMOKE TEST - not a research result]" if df["is_standin"].any() else ""


def grouped_bar(df: pd.DataFrame, value: str, ylabel: str, title: str, path: Path) -> Optional[Path]:
    d = df.dropna(subset=[value])
    if d.empty:
        log.warning("Skipping '%s': metric unavailable for every tokenizer.", title)
        return None
    toks = _tok_order(d)
    langs = [l for l in ["hi", "mr", "ta", "bn"] if l in set(d["language"])] or sorted(d["language"].unique())
    width = 0.8 / max(len(toks), 1)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(langs) * max(1, len(toks) / 4)), 5.5))
    cmap = plt.get_cmap("tab20")
    for i, t in enumerate(toks):
        vals = []
        for l in langs:
            r = d[(d["tokenizer"] == t) & (d["language"] == l)][value]
            vals.append(r.iloc[0] if len(r) else np.nan)
        ax.bar(np.arange(len(langs)) + i * width - 0.4 + width / 2, vals, width, label=t, color=cmap(i % 20))
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([_lang_label(l) for l in langs])
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Language")
    ax.set_title(title + _suffix(df), fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Tokenizer", fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reduction(red: pd.DataFrame, path: Path, smoke: bool) -> Optional[Path]:
    red = red[red["language"] != "ALL"].dropna(subset=["token_reduction_percent"])
    if red.empty:
        log.warning("Skipping reduction plot: no baseline was evaluated.")
        return None
    baselines = sorted(red["baseline"].unique())
    # show only custom tokenizers (spm_*) against each baseline
    red = red[red["tokenizer"].str.startswith("spm_")]
    if red.empty:
        return None
    langs = [l for l in ["hi", "mr", "ta", "bn"] if l in set(red["language"])]
    toks = sorted(red["tokenizer"].unique(), key=lambda t: (t.split("_")[1] != "multi", t))
    fig, axes = plt.subplots(len(baselines), 1, figsize=(10, 4.2 * len(baselines)), squeeze=False)
    cmap = plt.get_cmap("tab20")
    width = 0.8 / max(len(toks), 1)
    for ax, b in zip(axes[:, 0], baselines):
        for i, t in enumerate(toks):
            vals = []
            for l in langs:
                r = red[(red["baseline"] == b) & (red["tokenizer"] == t) & (red["language"] == l)]["token_reduction_percent"]
                vals.append(r.iloc[0] if len(r) else np.nan)
            ax.bar(np.arange(len(langs)) + i * width - 0.4 + width / 2, vals, width, label=t, color=cmap(i % 20))
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(langs)))
        ax.set_xticklabels([_lang_label(l) for l in langs])
        ax.set_ylabel("Token reduction (%)\n(positive = fewer tokens)")
        ax.set_xlabel("Language")
        ax.set_title(f"Token-count reduction relative to baseline: {b}" + ("  [SMOKE TEST]" if smoke else ""), fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Custom tokenizer", fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_vocab(vs: pd.DataFrame, path: Path, smoke: bool) -> Optional[Path]:
    vs = vs.dropna(subset=["tokens_per_word"])
    if vs.empty:
        log.warning("Skipping vocab-size plot: no custom tokenizers found.")
        return None
    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.get_cmap("tab10")
    for i, lang in enumerate(sorted(vs["language"].unique())):
        for kind, ls, mk in (("custom_multilingual", "-", "o"), ("custom_language_specific", "--", "s")):
            g = vs[(vs["language"] == lang) & (vs["kind"] == kind)].sort_values("vocab_size")
            if len(g):
                ax.plot(g["vocab_size"], g["tokens_per_word"], ls, marker=mk, color=cmap(i),
                        label=f"{_lang_label(lang)} - {'multilingual' if kind.endswith('multilingual') else 'language-specific'}")
    ax.set_xlabel("SentencePiece vocabulary size (tokens)")
    ax.set_ylabel("Tokens per word (whitespace words)")
    ax.set_title("Vocabulary size vs tokens per word (held-out test set)" + ("  [SMOKE TEST]" if smoke else ""), fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_heatmap(df: pd.DataFrame, path: Path) -> Optional[Path]:
    piv = df.pivot_table(index="tokenizer", columns="language", values="tokens_per_word")
    if piv.empty:
        return None
    piv = piv.reindex(index=_tok_order(df), columns=[l for l in ["hi", "mr", "ta", "bn"] if l in piv.columns])
    fig, ax = plt.subplots(figsize=(7, max(3, 0.38 * len(piv) + 1.5)))
    im = ax.imshow(piv.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([_lang_label(c) for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", color="white" if not np.isnan(v) and v > np.nanmedian(piv.values) else "black", fontsize=8)
    ax.set_xlabel("Language")
    ax.set_ylabel("Tokenizer")
    ax.set_title("Tokens per word (lower = more efficient)" + _suffix(df), fontsize=10)
    fig.colorbar(im, ax=ax, label="Tokens per word")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_plots(results_dir: Path, plots_dir: Path) -> List[Path]:
    f = results_dir / "metrics_by_tokenizer_language.csv"
    if not f.is_file():
        raise FileNotFoundError(f"{f} not found. Run the evaluation first "
                                "(python -m src.evaluation.evaluate_tokenizers).")
    by_lang = pd.read_csv(f)
    if by_lang.empty:
        raise ValueError(f"{f} is empty; nothing to plot.")
    red = pd.read_csv(results_dir / "token_reduction_vs_baseline.csv")
    vs = pd.read_csv(results_dir / "vocab_size_comparison.csv")
    smoke = bool(by_lang["is_standin"].any())
    plots_dir.mkdir(parents=True, exist_ok=True)
    made = [
        grouped_bar(by_lang, "tokens_per_word", "Tokens per word (whitespace words)",
                    "Tokens per word by language and tokenizer", plots_dir / "01_tokens_per_word.png"),
        grouped_bar(by_lang, "tokens_per_sentence", "Tokens per sentence (one line = one sentence)",
                    "Tokens per sentence by language and tokenizer", plots_dir / "02_tokens_per_sentence.png"),
        grouped_bar(by_lang, "multi_token_word_pct", "Words split into >= 2 tokens (%)",
                    "Multi-token word percentage (offset-based alignment)", plots_dir / "03_multi_token_word_pct.png"),
        plot_reduction(red, plots_dir / "04_token_reduction_vs_baseline.png", smoke),
        plot_vocab(vs, plots_dir / "05_vocab_size_vs_tokens_per_word.png", smoke),
        plot_heatmap(by_lang, plots_dir / "06_heatmap_tokens_per_word.png"),
    ]
    made = [m for m in made if m]
    for m in made:
        log.info("Wrote %s", m)
    return made


def main(argv=None) -> List[Path]:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--results-dir", default=None, help="directory containing the evaluation CSVs")
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    res = resolve_path(args.results_dir) if args.results_dir else dir_of(cfg, "results_dir")
    out = resolve_path(args.output) if args.output else dir_of(cfg, "plots_dir")
    return generate_plots(res, out)


if __name__ == "__main__":
    main()
