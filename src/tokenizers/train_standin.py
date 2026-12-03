"""SMOKE-TEST ONLY: train a tiny byte-level BPE as an offline stand-in "baseline".

It exercises the Hugging Face (fast tokenizer + offset mapping) code path without
downloading anything. It is NOT GPT-2, Llama or Qwen and must never be cited as
a result about them. Trained on the TRAIN split only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import add_common_args, config_from_args, dir_of
from src.data.loading import iter_split_lines
from src.utils import get_logger, write_json

log = get_logger("train_standin")


def train_standin(cfg: dict, output: Path = None) -> Path:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    scfg = cfg.get("standin") or {}
    out = Path(output) if output else dir_of(cfg, "models_dir") / scfg.get("dir_name", "standin_bytelevel_bpe")
    processed = dir_of(cfg, "processed_dir")
    lines = [l for lang in cfg["languages"] for l in iter_split_lines(processed, lang, "train")]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=int(scfg.get("vocab_size", 400)),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>"], show_progress=False)
    tok.train_from_iterator(lines, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>")
    out.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(out))
    write_json(out / "STANDIN_README.json", {
        "warning": "SMOKE-TEST STAND-IN. Not GPT-2/Llama/Qwen. Do not cite results.",
        "trained_on": "train split of the smoke sample, all four languages",
        "vocab_size": len(fast)})
    log.info("Stand-in tokenizer saved to %s (vocab %d)", out, len(fast))
    return out


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args)
    return train_standin(cfg, Path(args.output) if args.output else None)


if __name__ == "__main__":
    main()
