"""Step 1: prepare corpora.

    python -m src.data.prepare_data --smoke-test
    python -m src.data.prepare_data --language hi --input my_hindi.txt --license "CC0" --output data/processed

Reads each language's configured source, cleans + deduplicates, creates
deterministic train/validation/test splits and writes
    <processed_dir>/<lang>/{train,validation,test}.txt
    <processed_dir>/manifest.json   (sources, licenses, settings, statistics)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, List, Optional

from src.config import add_common_args, config_from_args, dir_of
from src.data.cleaning import CleaningConfig, clean_corpus, split_sentences
from src.data.splitting import SPLITS, assert_no_overlap, split_lines
from src.utils import (get_logger, read_lines, resolve_path, sha256_file, write_json)

log = get_logger("prepare_data")


def corpus_stats(lines: List[str]) -> dict:
    """Lines, characters (Unicode code points), whitespace-words and UTF-8 size."""
    chars = sum(len(x) for x in lines)
    words = sum(len(x.split()) for x in lines)
    nbytes = sum(len(x.encode("utf-8")) + 1 for x in lines)  # +1 for the newline
    return {"lines": len(lines), "chars": chars, "words": words,
            "bytes_utf8": nbytes, "approx_size_mb": round(nbytes / 1e6, 4)}


def _iter_hf_dataset(src: dict, max_lines: Optional[int]) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("The 'datasets' package is required for hf_dataset sources.") from e
    try:
        ds = load_dataset(src["name"], src.get("config"), split=src.get("split", "train"), streaming=True)
        n = 0
        for row in ds:
            for line in str(row[src.get("text_field", "text")]).split("\n"):
                yield line
                n += 1
                if max_lines is not None and n >= max_lines:
                    return
    except Exception as e:
        raise RuntimeError(
            f"Could not load Hugging Face dataset {src.get('name')} ({src.get('config')}): {e}\n"
            "Check your internet connection / dataset id, or switch this language to "
            "a local_text source in the config. No substitute data is generated.") from e


def iter_raw_lines(lang: str, src: dict, raw_dir: Path, cache_raw: bool, max_lines: Optional[int]):
    """Yield raw lines for one language. Returns (iterator, raw_file_or_None)."""
    stype = src.get("type")
    if stype == "local_text":
        paths = src.get("paths") or [src.get("path")]
        if not paths or paths == [None]:
            raise ValueError(f"[{lang}] local_text source needs 'path' or 'paths'.")
        resolved = [resolve_path(p) for p in paths]
        for p in resolved:
            if not p.is_file():
                raise FileNotFoundError(
                    f"[{lang}] input file not found: {p}\n"
                    "Fix the path in the config / --input. No synthetic data is substituted.")

        def gen():
            n = 0
            for p in resolved:
                for line in read_lines(p):
                    if max_lines is not None and n >= max_lines:
                        return
                    yield line
                    n += 1
        return gen(), [str(p) for p in resolved]
    if stype == "hf_dataset":
        cache = raw_dir / f"{lang}.txt"
        if cache_raw and cache.is_file():
            log.info("[%s] using cached raw file %s (delete it to re-download)", lang, cache)
            return read_lines(cache, max_lines), [str(cache)]
        eff_max = max_lines if max_lines is not None else src.get("max_lines")

        def gen():
            if cache_raw:
                raw_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(".txt.part")  # only renamed on success: no half-written cache
                try:
                    with open(tmp, "w", encoding="utf-8") as f:
                        for line in _iter_hf_dataset(src, eff_max):
                            f.write(line.replace("\r", " ") + "\n")
                            yield line
                    tmp.replace(cache)
                finally:
                    if tmp.exists():
                        tmp.unlink()
            else:
                yield from _iter_hf_dataset(src, eff_max)
        return gen(), [str(cache)] if cache_raw else None
    raise ValueError(f"[{lang}] unknown source type {stype!r} (use 'local_text' or 'hf_dataset').")


def prepare_language(lang: str, cfg: dict, processed_dir: Path, max_lines: Optional[int] = None) -> dict:
    data_cfg = cfg["data"]
    if lang not in data_cfg["sources"]:
        raise ValueError(f"No data source configured for language '{lang}'.")
    src = data_cfg["sources"][lang]
    cleaning = CleaningConfig.from_dict(data_cfg.get("cleaning"))
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])

    raw_iter, raw_files = iter_raw_lines(lang, src, raw_dir, data_cfg.get("cache_raw", False), max_lines)
    if data_cfg.get("sentence_split", False):
        raw_iter = (s for line in raw_iter for s in (split_sentences(line) or [""]))
    lines, clean_stats = clean_corpus(raw_iter, lang, cleaning)
    if not lines:
        raise ValueError(
            f"[{lang}] no usable lines after cleaning (read {clean_stats['lines_in']}, "
            f"dropped {clean_stats['dropped']}). Is the input empty or in the wrong script?")

    splits = split_lines(lines, data_cfg["split"], cfg["seed"])
    assert_no_overlap(splits)

    out_files = {}
    for name in SPLITS:
        p = processed_dir / lang / f"{name}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for line in splits[name]:
                f.write(line + "\n")
        out_files[name] = {"path": str(p), "sha256": sha256_file(p), **corpus_stats(splits[name])}
    stats = {
        "source": src, "raw_files": raw_files, "license": src.get("license", "unspecified"),
        "cleaning_report": clean_stats, "cleaned_total": corpus_stats(lines), "splits": out_files,
    }
    log.info("[%s] kept %d/%d lines -> train %d / val %d / test %d", lang, len(lines),
             clean_stats["lines_in"], len(splits["train"]), len(splits["validation"]), len(splits["test"]))
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--input", default=None,
                   help="UTF-8 text file (one example per line); needs exactly one --language")
    p.add_argument("--license", default="unspecified (user-supplied)", help="license note for --input")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    if args.input:
        if not args.language or len(args.language) != 1:
            raise SystemExit("--input requires exactly one --language (e.g. --language hi).")
        lang = args.language[0]
        cfg["data"]["sources"][lang] = {"type": "local_text", "path": args.input, "license": args.license}
    processed_dir = resolve_path(args.output) if args.output else dir_of(cfg, "processed_dir")

    manifest = {"seed": cfg["seed"], "config_file": cfg.get("_config_path"),
                "split_ratios": cfg["data"]["split"], "cleaning": cfg["data"].get("cleaning"),
                "sentence_split": cfg["data"].get("sentence_split", False),
                "word_definition": "whitespace-separated chunks (Python str.split())",
                "sentence_definition": "one line of the processed file (one example)",
                "languages": {}}
    for lang in cfg["languages"]:
        manifest["languages"][lang] = prepare_language(lang, cfg, processed_dir, args.max_samples)
    write_json(processed_dir / "manifest.json", manifest)
    log.info("Wrote %s", processed_dir / "manifest.json")
    for lang, st in manifest["languages"].items():
        t = st["cleaned_total"]
        print(f"{lang}: {t['lines']} lines, {t['words']} words, {t['chars']} chars, ~{t['approx_size_mb']} MB")
    return manifest


if __name__ == "__main__":
    main()
