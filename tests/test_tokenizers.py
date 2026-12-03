import json
import os

import pytest

from src.config import apply_workdir, load_config
from src.data.loading import iter_split_lines
from src.tokenizers.registry import HFAdapter, SPMAdapter, build_adapter
from src.tokenizers.train_sentencepiece import (balance_languages, check_vocab_feasible, train_all, train_one)
from src.tokenizers.train_standin import train_standin


@pytest.fixture(scope="module")
def trained(prepared):
    wd, cfg = prepared
    cfg["training"] = {**cfg["training"], "train_language_specific": False}
    metas = train_all(cfg, vocab_sizes=[300])
    return wd, cfg, metas


def test_spm_training_outputs(trained):
    _, cfg, metas = trained
    m = metas[0]
    assert m["name"] == "spm_multi_v300" and m["actual_vocab_size"] == 300
    assert os.path.isfile(m["model_file"]) and os.path.isfile(m["vocab_file"])
    assert m["trained_on_split"] == "train" and set(m["languages"]) == {"hi", "mr", "ta", "bn"}
    assert abs(sum(m["language_char_proportions"].values()) - 1) < 0.01
    assert m["seed"] == 42 and m["corpus_lines"] == 4 * 28


def test_training_corpus_contains_only_train_lines(trained):
    wd, cfg, metas = trained
    proc = wd / cfg["paths"]["processed_dir"]
    heldout = {l for lang in cfg["languages"] for sp in ("validation", "test") for l in iter_split_lines(proc, lang, sp)}
    from src.tokenizers.train_sentencepiece import load_train_lines
    train = {l for lang in cfg["languages"] for l in load_train_lines(proc, lang)}
    assert not (train & heldout)


def test_balance_modes():
    d = {"a": ["x" * 3] * 10, "b": ["y" * 6] * 4}
    assert {k: len(v) for k, v in balance_languages(d, "lines", 1).items()} == {"a": 4, "b": 4}
    ch = balance_languages(d, "chars", 1)
    assert sum(map(len, ch["a"])) >= sum(map(len, ch["b"])) - 3 and len(ch["b"]) == 4
    assert balance_languages(d, "none", 1) is d
    with pytest.raises(ValueError):
        balance_languages(d, "bogus", 1)


def test_vocab_feasibility_validation():
    lines = ["आज मौसम अच्छा है"] * 5
    with pytest.raises(ValueError, match="too small"):
        check_vocab_feasible(lines, 5, False)
    with pytest.raises(ValueError, match="byte-fallback"):
        check_vocab_feasible(lines, 200, True)
    assert check_vocab_feasible(lines, 100, False)["distinct_characters"] > 0


def test_training_deterministic(prepared, tmp_path):
    wd, cfg = prepared
    from src.tokenizers.train_sentencepiece import load_train_lines
    lines = {"hi": load_train_lines(wd / cfg["paths"]["processed_dir"], "hi")}
    a = train_one("m", lines, 150, tmp_path / "a", cfg["training"], 42, "language_specific", "hi")
    b = train_one("m", lines, 150, tmp_path / "b", cfg["training"], 42, "language_specific", "hi")
    assert a["corpus_sha256"] == b["corpus_sha256"]
    assert a["vocab_sha256"] == b["vocab_sha256"]          # identical learned vocabulary + scores
    import sentencepiece as spm
    sa, sb = spm.SentencePieceProcessor(model_file=a["model_file"]), spm.SentencePieceProcessor(model_file=b["model_file"])
    probe = ["आज मौसम बहुत सुहावना है।", "समुद्र के किनारे"]
    assert sa.encode(probe) == sb.encode(probe)


def test_spm_too_large_vocab_gives_clear_error(prepared, tmp_path):
    wd, cfg = prepared
    lines = {"hi": ["आज मौसम अच्छा है", "कल बारिश होगी", "वह घर गया"] * 2}
    with pytest.raises(ValueError):
        train_one("m", lines, 5000, tmp_path, cfg["training"], 1, "language_specific", "hi")


def test_spm_adapter_counts_match_native_api(trained):
    _, cfg, metas = trained
    ad = SPMAdapter("x", metas[0]["model_file"])
    texts = ["आज मौसम बहुत सुहावना है।", "வானிலை இனிமையாக இருக்கிறது."]
    res = ad.analyze_batch(texts)
    assert res.token_counts == [len(ad.sp.encode(t)) for t in texts]
    assert res.unk_counts == [0, 0]
    assert all(f is not None and f[0] == len(t.split()) for f, t in zip(res.word_fragmentation, texts))


def test_spm_alignment_offsets_are_surface_consistent(trained):
    _, _, metas = trained
    ad = SPMAdapter("x", metas[0]["model_file"])
    t = "आज मौसम बहुत सुहावना है।"
    protos = ad.sp.encode([t], return_type="proto")
    b = t.encode()
    for pc in protos[0].pieces:
        assert b[pc.begin:pc.end].decode() == pc.surface


def test_spm_adapter_empty_batch_and_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        SPMAdapter("x", str(tmp_path / "nope.model"))


@pytest.fixture(scope="module")
def local_hf(prepared):
    wd, cfg = prepared
    return train_standin(cfg)


def test_hf_adapter_local_checkpoint_excludes_special_tokens(local_hf):
    ad = build_adapter({"name": "t", "type": "hf", "checkpoint": str(local_hf)})
    assert isinstance(ad, HFAdapter) and ad.alignment_supported
    texts = ["आज मौसम बहुत सुहावना है।", "hello world"]
    res = ad.analyze_batch(texts)
    expected = [len(ad.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    assert res.token_counts == expected
    assert all(f is not None and f[0] == len(t.split()) for f, t in zip(res.word_fragmentation, texts))
    assert res.word_fragmentation[0][1] >= 1   # byte-level BPE splits Hindi words


def test_hf_adapter_missing_checkpoint_raises():
    with pytest.raises(Exception):
        build_adapter({"name": "t", "type": "hf", "checkpoint": "/definitely/not/here/xyz"})


def test_unknown_adapter_type():
    with pytest.raises(ValueError):
        build_adapter({"name": "t", "type": "nope"})
