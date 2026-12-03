"""Step 2: train custom SentencePiece BPE tokenizers (training split ONLY).

    python -m src.tokenizers.train_sentencepiece --smoke-test
    python -m src.tokenizers.train_sentencepiece --vocab-size 16000 --language hi mr

Outputs  <models_dir>/<name>/<name>.model, <name>.vocab, training_metadata.json
    spm_multi_v<V>   multilingual model trained on a balanced mixture
    spm_<lang>_v<V>  optional language-specific models
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from src.config import add_common_args, config_from_args, dir_of
from src.data.loading import iter_split_lines
from src.utils import get_logger, sha256_file, write_json

log = get_logger("train_sentencepiece")

N_SPECIAL = 3  # <unk>, <s>, </s>  (SentencePiece defaults; pad disabled)


def load_train_lines(processed_dir, lang: str, max_lines: Optional[int] = None, seed: int = 42) -> List[str]:
    """Read a language's TRAIN split (never validation/test). Optionally subsample deterministically."""
    lines = list(iter_split_lines(processed_dir, lang, "train"))
    if not lines:
        raise ValueError(f"Training split for '{lang}' is empty.")
    if max_lines is not None and len(lines) > max_lines:
        idx = sorted(random.Random(seed).sample(range(len(lines)), max_lines))
        lines = [lines[i] for i in idx]
    return lines


def balance_languages(per_lang: Dict[str, List[str]], mode: str, seed: int) -> Dict[str, List[str]]:
    """Balanced mixture: equal #lines ('lines'), equal #characters ('chars') or untouched ('none').

    Larger languages are *truncated* (after a seeded shuffle); small ones are never repeated.
    """
    if mode == "none":
        return per_lang
    rng = random.Random(seed)
    shuffled = {}
    for lang in sorted(per_lang):
        lines = list(per_lang[lang])
        rng.shuffle(lines)
        shuffled[lang] = lines
    out = {}
    if mode == "lines":
        n = min(len(v) for v in shuffled.values())
        out = {lang: v[:n] for lang, v in shuffled.items()}
    elif mode == "chars":
        budget = min(sum(len(x) for x in v) for v in shuffled.values())
        for lang, v in shuffled.items():
            taken, used = [], 0
            for line in v:
                if used >= budget:
                    break
                taken.append(line)
                used += len(line)
            out[lang] = taken
    else:
        raise ValueError(f"Unknown balance mode {mode!r} (use lines | chars | none).")
    return out


def check_vocab_feasible(corpus_lines: List[str], vocab_size: int, byte_fallback: bool) -> dict:
    """Raise ValueError when `vocab_size` cannot possibly work for this corpus."""
    chars = {ch for line in corpus_lines for ch in line if not ch.isspace()}
    n_words = sum(len(line.split()) for line in corpus_lines)
    minimum = len(chars) + N_SPECIAL + 1 + (256 if byte_fallback else 0)  # +1 for the '▁' piece
    if vocab_size <= minimum:
        raise ValueError(
            f"vocab_size={vocab_size} is too small: the corpus has {len(chars)} distinct characters "
            f"(+{N_SPECIAL} special tokens, +1 word-boundary piece"
            f"{', +256 byte-fallback pieces' if byte_fallback else ''}), so at least {minimum + 1} is required.")
    warn = None
    if n_words < vocab_size:
        warn = (f"corpus has only {n_words} words for vocab_size={vocab_size}; "
                "the vocabulary may not be reachable or will be mostly rare pieces.")
        log.warning(warn)
    return {"distinct_characters": len(chars), "minimum_vocab_size": minimum + 1, "words": n_words, "warning": warn}


def train_one(name: str, lines_by_lang: Dict[str, List[str]], vocab_size: int, models_dir: Path,
              tcfg: dict, seed: int, scope: str, language: Optional[str]) -> dict:
    import sentencepiece as spm

    corpus_lines = [l for v in lines_by_lang.values() for l in v]
    if not corpus_lines:
        raise ValueError(f"No training lines for {name}.")
    byte_fallback = bool(tcfg.get("byte_fallback", False))
    feas = check_vocab_feasible(corpus_lines, vocab_size, byte_fallback)

    out_dir = models_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / name
    # interleave languages in a seeded order so no language comes as one block
    mixed = list(corpus_lines)
    random.Random(seed).shuffle(mixed)
    fd, tmp_path = tempfile.mkstemp(suffix=".txt", dir=out_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for line in mixed:
                f.write(line + "\n")
        corpus_sha = sha256_file(tmp_path)
        params = dict(
            input=tmp_path, model_prefix=str(prefix), vocab_size=vocab_size,
            model_type=tcfg.get("model_type", "bpe"),
            character_coverage=float(tcfg.get("character_coverage", 0.9995)),
            byte_fallback=byte_fallback,
            normalization_rule_name="identity",  # data already NFC-normalised; keep text untouched
            num_threads=int(tcfg.get("num_threads", 1)),
            shuffle_input_sentence=False, input_sentence_size=0, minloglevel=2,
        )
        log.info("Training %s (vocab %d, %d lines)...", name, vocab_size, len(mixed))
        try:
            spm.SentencePieceTrainer.train(**params)
        except RuntimeError as e:
            raise ValueError(
                f"SentencePiece could not train {name} with vocab_size={vocab_size}: {e}\n"
                "Usually the corpus is too small for this vocabulary size. "
                "Lower --vocab-size or use more training data.") from e
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    per_lang = {l: {"lines": len(v), "chars": sum(len(x) for x in v), "words": sum(len(x.split()) for x in v)}
                for l, v in lines_by_lang.items()}
    total_chars = sum(d["chars"] for d in per_lang.values()) or 1
    meta = {
        "kind": "sentencepiece", "name": name, "scope": scope, "language": language,
        "languages": sorted(lines_by_lang), "requested_vocab_size": vocab_size,
        "actual_vocab_size": sp.get_piece_size(), "model_file": str(prefix) + ".model",
        "vocab_file": str(prefix) + ".vocab", "model_sha256": sha256_file(str(prefix) + ".model"),
        "vocab_sha256": sha256_file(str(prefix) + ".vocab"),
        "trained_on_split": "train", "corpus_sha256": corpus_sha, "corpus_lines": len(mixed),
        "per_language": per_lang,
        "language_char_proportions": {l: round(d["chars"] / total_chars, 4) for l, d in per_lang.items()},
        "balance_mode": tcfg.get("balance"), "seed": seed, "feasibility": feas,
        "spm_params": {k: v for k, v in params.items() if k not in ("input", "model_prefix")},
        "sentencepiece_version": spm.__version__,
        "note": ("BPE training in SentencePiece is deterministic for identical input and num_threads=1. Compare "
                 "vocab_sha256 to check reproducibility: the .model file also embeds the (temporary) input path, "
                 "so model_sha256 can differ between runs even when the learned vocabulary is identical."),
    }
    write_json(out_dir / "training_metadata.json", meta)
    return meta


def train_all(cfg: dict, vocab_sizes: Optional[List[int]] = None, max_samples: Optional[int] = None,
              output: Optional[Path] = None) -> List[dict]:
    tcfg = cfg["training"]
    processed = dir_of(cfg, "processed_dir")
    models_dir = Path(output) if output else dir_of(cfg, "models_dir")
    seed = cfg["seed"]
    langs = cfg["languages"]
    cap = max_samples if max_samples is not None else tcfg.get("max_lines_per_language")
    per_lang = {l: load_train_lines(processed, l, cap, seed) for l in langs}
    results = []
    if tcfg.get("train_multilingual", True):
        mixed = balance_languages(per_lang, tcfg.get("balance", "lines"), seed)
        for v in (vocab_sizes or tcfg["vocab_sizes"]):
            results.append(train_one(f"spm_multi_v{v}", mixed, v, models_dir, tcfg, seed, "multilingual", None))
    if tcfg.get("train_language_specific", False):
        sizes = vocab_sizes or tcfg.get("language_specific_vocab_sizes") or tcfg["vocab_sizes"]
        for l in langs:
            for v in sizes:
                results.append(train_one(f"spm_{l}_v{v}", {l: per_lang[l]}, v, models_dir, tcfg, seed,
                                         "language_specific", l))
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--vocab-size", type=int, nargs="+", default=None, help="one or more vocabulary sizes")
    p.add_argument("--language-specific", action="store_true", help="also train per-language models")
    return p


def main(argv=None) -> List[dict]:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    if args.language_specific:
        cfg["training"]["train_language_specific"] = True
    out = Path(args.output) if args.output else None
    results = train_all(cfg, args.vocab_size, args.max_samples, out)
    for m in results:
        print(f"{m['name']}: vocab={m['actual_vocab_size']} lines={m['corpus_lines']} -> {m['model_file']}")
    return results


if __name__ == "__main__":
    main()
