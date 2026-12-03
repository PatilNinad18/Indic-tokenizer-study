"""Uniform adapters around different tokenizer back-ends.

Every adapter exposes ``analyze_batch(texts) -> BatchAnalysis`` which uses the
tokenizer's REAL encoding API. Automatically added special tokens (BOS/EOS...)
are NOT included in token counts (``add_special_tokens=False``).
Two back-ends:  HFAdapter (Hugging Face)  and  SPMAdapter (SentencePiece model).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from src.evaluation.alignment import (char_spans_to_byte_spans, count_multi_token_words,
                                      offsets_valid, word_spans)
from src.utils import resolve_path


@dataclass
class BatchAnalysis:
    token_counts: List[int]                              # tokens per text
    unk_counts: Optional[List[int]] = None               # <unk> tokens per text (None if n/a)
    # per text: (n_words, n_multi_token_words) or None when alignment is unreliable/unavailable
    word_fragmentation: Optional[List[Optional[Tuple[int, int]]]] = None


class TokenizerAdapter:
    name: str
    vocab_size: int
    backend: str
    alignment_supported: bool = False

    def analyze_batch(self, texts: Sequence[str]) -> BatchAnalysis:  # pragma: no cover - interface
        raise NotImplementedError


class HFAdapter(TokenizerAdapter):
    """Hugging Face tokenizer (hub id or local directory)."""

    backend = "huggingface"

    def __init__(self, name: str, checkpoint: str, revision: Optional[str] = None):
        from transformers import AutoTokenizer  # lazy: keeps import-time light

        local = resolve_path(checkpoint)
        source = str(local) if local.exists() else checkpoint
        kwargs = {"use_fast": True, "trust_remote_code": False}
        if revision:
            kwargs["revision"] = revision
        token = os.environ.get("HF_TOKEN")
        if token and not local.exists():
            kwargs["token"] = token
        self.name = name
        self.checkpoint = checkpoint
        self.tok = AutoTokenizer.from_pretrained(source, **kwargs)
        self.tok.model_max_length = 10 ** 12  # we never truncate; silence length warnings
        self.vocab_size = len(self.tok)
        self.alignment_supported = bool(getattr(self.tok, "is_fast", False))
        self.unk_id = getattr(self.tok, "unk_token_id", None)

    def analyze_batch(self, texts: Sequence[str]) -> BatchAnalysis:
        texts = list(texts)
        if not texts:
            return BatchAnalysis([], [], [])
        kw = dict(add_special_tokens=False, truncation=False, padding=False,
                  return_attention_mask=False, return_token_type_ids=False)
        offsets = None
        if self.alignment_supported:
            try:
                enc = self.tok(texts, return_offsets_mapping=True, **kw)
                offsets = enc["offset_mapping"]
            except (NotImplementedError, ValueError, TypeError):
                self.alignment_supported = False
        if offsets is None:
            enc = self.tok(texts, **kw)
        ids = enc["input_ids"]
        counts = [len(x) for x in ids]
        unk = ([sum(1 for t in row if t == self.unk_id) for row in ids]
               if self.unk_id is not None else None)
        frag = None
        if offsets is not None:
            frag = []
            for text, offs in zip(texts, offsets):
                offs = [tuple(o) for o in offs]
                if offsets_valid(offs, len(text)):
                    spans = word_spans(text)
                    frag.append((len(spans), count_multi_token_words(spans, offs)))
                else:
                    frag.append(None)  # unreliable -> excluded, coverage is reported
        return BatchAnalysis(counts, unk, frag)


class SPMAdapter(TokenizerAdapter):
    """A SentencePiece .model file (e.g. the ones trained by this project)."""

    backend = "sentencepiece"
    alignment_supported = True

    def __init__(self, name: str, model_file: str):
        import sentencepiece as spm

        p = resolve_path(model_file)
        if not p.is_file():
            raise FileNotFoundError(f"SentencePiece model not found: {p}")
        self.name = name
        self.sp = spm.SentencePieceProcessor(model_file=str(p))
        self.vocab_size = self.sp.get_piece_size()
        self.unk_id = self.sp.unk_id()

    def analyze_batch(self, texts: Sequence[str]) -> BatchAnalysis:
        texts = list(texts)
        if not texts:
            return BatchAnalysis([], [], [])
        protos = self.sp.encode(texts, return_type="proto")  # no BOS/EOS unless configured
        counts, unk, frag = [], [], []
        for text, proto in zip(texts, protos):
            pieces = proto.pieces
            counts.append(len(pieces))
            unk.append(sum(1 for pc in pieces if pc.id == self.unk_id))
            offs = [(pc.begin, pc.end) for pc in pieces]  # UTF-8 byte offsets into `text`
            if offsets_valid(offs, len(text.encode("utf-8"))):
                spans = word_spans(text)
                bspans = char_spans_to_byte_spans(text, spans)
                frag.append((len(spans), count_multi_token_words(bspans, offs)))
            else:
                frag.append(None)
        return BatchAnalysis(counts, unk, frag)


def build_adapter(entry: dict) -> TokenizerAdapter:
    """Create an adapter from a config entry (see configs/default.yaml)."""
    kind = entry.get("type")
    if kind == "hf":
        return HFAdapter(entry["name"], entry["checkpoint"], entry.get("revision"))
    if kind == "sentencepiece":
        return SPMAdapter(entry["name"], entry["model_file"])
    raise ValueError(f"Unknown tokenizer type {kind!r} for {entry.get('name')!r} (use 'hf' or 'sentencepiece').")
