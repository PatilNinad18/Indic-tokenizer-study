import json
import math

import pandas as pd
import pytest

from src.data import prepare_data
from src.evaluation import evaluate_tokenizers
from src.utils import REPO_ROOT, sha256_file

SCHEMA = {"tokenizer", "model_id", "kind", "role", "is_standin", "vocab_size", "language", "split",
          "n_sentences", "n_words", "n_chars", "n_tokens", "tokens_per_word", "tokens_per_sentence",
          "chars_per_token", "median_tokens_per_sentence", "p95_tokens_per_sentence",
          "multi_token_word_pct", "alignment_coverage", "unk_tokens"}


def test_prepare_is_reproducible(tmp_path):
    prepare_data.main(["--smoke-test", "--workdir", str(tmp_path / "a")])
    prepare_data.main(["--smoke-test", "--workdir", str(tmp_path / "b")])
    for lang in ("hi", "mr", "ta", "bn"):
        for sp in ("train", "validation", "test"):
            fa = tmp_path / "a/data/processed_smoke" / lang / f"{sp}.txt"
            fb = tmp_path / "b/data/processed_smoke" / lang / f"{sp}.txt"
            assert sha256_file(fa) == sha256_file(fb)


def test_manifest_records_source_license_settings(prepared):
    wd, cfg = prepared
    m = json.loads((wd / "data/processed_smoke/manifest.json").read_text(encoding="utf-8"))
    hi = m["languages"]["hi"]
    assert hi["license"].startswith("CC0") and hi["source"]["type"] == "local_text"
    assert m["cleaning"]["unicode_normalization"] == "NFC" and m["seed"] == 42
    t = hi["splits"]["train"]
    assert {"lines", "chars", "words", "bytes_utf8", "approx_size_mb", "sha256"} <= set(t)


def test_splits_do_not_overlap(prepared):
    wd, _ = prepared
    from src.data.splitting import assert_no_overlap
    for lang in ("hi", "mr", "ta", "bn"):
        s = {sp: (wd / "data/processed_smoke" / lang / f"{sp}.txt").read_text(encoding="utf-8").splitlines()
             for sp in ("train", "validation", "test")}
        assert all(s.values())
        assert_no_overlap(s)


def test_prepare_missing_input_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        prepare_data.main(["--smoke-test", "--workdir", str(tmp_path), "--language", "hi",
                           "--input", str(tmp_path / "missing.txt")])


def test_prepare_empty_input_file(tmp_path):
    empty = tmp_path / "e.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable lines"):
        prepare_data.main(["--smoke-test", "--workdir", str(tmp_path), "--language", "hi", "--input", str(empty)])


def test_prepare_input_requires_one_language(tmp_path):
    with pytest.raises(SystemExit):
        prepare_data.main(["--smoke-test", "--workdir", str(tmp_path), "--input", "x.txt"])


def test_prepare_wrong_script_only_file(tmp_path):
    f = tmp_path / "en.txt"
    f.write_text("\n".join(f"english line number {i} is here" for i in range(30)), encoding="utf-8")
    with pytest.raises(ValueError, match="no usable lines"):
        prepare_data.main(["--smoke-test", "--workdir", str(tmp_path), "--language", "hi", "--input", str(f)])


def test_evaluate_without_prepared_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="data preparation"):
        evaluate_tokenizers.main(["--smoke-test", "--workdir", str(tmp_path)])


def test_unreachable_pretrained_tokenizer_is_reported_not_faked(tmp_path):
    """A tokenizer that cannot be loaded must show up as FAILED and produce NO metrics."""
    from run_all_helper import run_smoke
    wd = run_smoke(tmp_path)
    from src.config import apply_workdir, load_config
    cfg = apply_workdir(load_config(smoke=True), wd)
    cfg["evaluation"]["tokenizers"].append({"name": "ghost", "type": "hf", "checkpoint": "no-such-org/no-such-model-xyz", "role": "baseline"})
    res = evaluate_tokenizers.run_evaluation(cfg, output=wd / "res_ghost")
    st = res["tokenizer_status"]
    assert st.loc[st.tokenizer == "ghost", "status"].iloc[0] == "FAILED"
    assert "ghost" not in set(res["metrics_by_tokenizer_language"]["tokenizer"])
    assert "ghost" in (wd / "res_ghost" / "summary_report.md").read_text(encoding="utf-8")


def test_full_smoke_pipeline_schemas_and_outputs(tmp_path):
    from run_all_helper import run_smoke
    wd = run_smoke(tmp_path)
    res = wd / "results/smoke"
    by = pd.read_csv(res / "metrics_by_tokenizer_language.csv")
    assert SCHEMA <= set(by.columns)
    # same test examples for every tokenizer
    assert by.groupby("language")[["n_sentences", "n_words", "n_chars"]].nunique().max().max() == 1
    assert by["n_tokens"].gt(0).all() and by["tokens_per_word"].gt(0).all()
    # tokens_per_word consistent with raw counts
    assert (by["tokens_per_word"] - by["n_tokens"] / by["n_words"]).abs().max() < 1e-12
    # reduction CSV agrees with the documented formula
    red = pd.read_csv(res / "token_reduction_vs_baseline.csv")
    r = red.iloc[0]
    assert r["token_reduction_percent"] == pytest.approx(100 * (r["baseline_tokens"] - r["tokens"]) / r["baseline_tokens"])
    assert {"baseline", "tokenizer", "language", "token_reduction_percent"} <= set(red.columns)
    assert not red[red.baseline == red.tokenizer].shape[0]
    pooled = pd.read_csv(res / "metrics_by_tokenizer.csv")
    assert {"pooled_tokens_per_word", "macro_tokens_per_word"} <= set(pooled.columns)
    assert (res / "summary_report.md").read_text(encoding="utf-8").startswith("# Tokenizer evaluation summary")
    meta = json.loads((res / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["contains_standin_tokenizers"] is True and set(meta["test_file_sha256"]) == {"hi", "mr", "ta", "bn"}
    for name in ("01_tokens_per_word", "02_tokens_per_sentence", "03_multi_token_word_pct",
                 "04_token_reduction_vs_baseline", "05_vocab_size_vs_tokens_per_word", "06_heatmap_tokens_per_word"):
        f = wd / "plots/smoke" / f"{name}.png"
        assert f.is_file() and f.stat().st_size > 5000, name
    # max-samples limit is honoured
    cfg_args = ["--smoke-test", "--workdir", str(wd), "--max-samples", "2", "--output", str(wd / "res_small")]
    out = evaluate_tokenizers.main(cfg_args)["metrics_by_tokenizer_language"]
    assert out["n_sentences"].max() == 2


def test_failed_download_leaves_no_cache_file(tmp_path, monkeypatch):
    """Regression: an interrupted hf_dataset download must not leave a (empty) cache that is reused later."""
    def boom(src, max_lines):
        yield "आज मौसम अच्छा है"
        raise RuntimeError("network down")
    monkeypatch.setattr(prepare_data, "_iter_hf_dataset", boom)
    cfg = {"seed": 1, "paths": {"raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "p")},
           "data": {"sources": {"hi": {"type": "hf_dataset", "name": "x", "config": "y"}}, "cache_raw": True,
                    "cleaning": {}, "split": {"train": 0.8, "validation": 0.1, "test": 0.1}}}
    with pytest.raises(RuntimeError, match="network down"):
        prepare_data.prepare_language("hi", cfg, tmp_path / "p")
    assert list((tmp_path / "raw").glob("*")) == []
