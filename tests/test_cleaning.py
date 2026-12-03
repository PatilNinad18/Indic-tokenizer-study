import unicodedata

import pytest

from src.data.cleaning import CleaningConfig, clean_corpus, clean_line, script_ratio, split_sentences

CFG = CleaningConfig(min_chars=3)


def test_whitespace_collapsed_but_single_spaces_kept():
    out, why = clean_line("  आज   मौसम \t अच्छा\n है।  ", "hi", CFG)
    assert out == "आज मौसम अच्छा है।" and why is None


def test_empty_and_whitespace_only_dropped():
    assert clean_line("", "hi", CFG) == (None, "empty")
    assert clean_line("   \t ", "hi", CFG) == (None, "empty")


def test_replacement_char_is_malformed():
    assert clean_line("आज \ufffd मौसम", "hi", CFG)[1] == "replacement_char"


def test_wrong_script_dropped():
    assert clean_line("this is plain English text", "hi", CFG)[1] == "wrong_script"
    assert clean_line("আজ আবহাওয়া সুন্দর", "hi", CFG)[1] == "wrong_script"  # Bengali, not Devanagari
    assert clean_line("আজ আবহাওয়া সুন্দর", "bn", CFG)[0] is not None


def test_length_limits():
    assert clean_line("आज", "hi", CleaningConfig(min_chars=5))[1] == "too_short"
    assert clean_line("आज " * 10, "hi", CleaningConfig(min_chars=1, max_chars=10))[1] == "too_long"


@pytest.mark.parametrize("lang,text", [
    ("hi", "क्षत्रिय ज़रूरी दफ़्तर माँ गाँव"),
    ("mr", "ज्ञानेश्वर विद्यार्थ्यांना श्रेष्ठ"),
    ("ta", "கொண்டிருக்கிறார் சூரியன் ஸ்ரீ கௌரவம்"),
    ("bn", "বৈচিত্র্যে পৌঁছাবে ক্ষুদ্র যুক্তাক্ষর"),
])
def test_unicode_preserved_nfc(lang, text):
    out, _ = clean_line(text, lang, CFG)
    assert out == unicodedata.normalize("NFC", text)
    # every combining mark / virama is still there
    assert sum(unicodedata.category(c).startswith("M") for c in out) == \
        sum(unicodedata.category(c).startswith("M") for c in unicodedata.normalize("NFC", text))


def test_zwj_zwnj_preserved_but_other_invisible_chars_removed():
    text = "क्\u200dष और क्\u200cष\u200b\ufeff ठीक है"
    out, _ = clean_line(text, "hi", CFG)
    assert "\u200d" in out and "\u200c" in out
    assert "\u200b" not in out and "\ufeff" not in out


def test_nbsp_becomes_space():
    assert clean_line("आज\u00a0मौसम अच्छा", "hi", CFG)[0] == "आज मौसम अच्छा"


def test_normalization_can_be_disabled():
    cfg = CleaningConfig.from_dict({"unicode_normalization": "none", "min_chars": 1})
    assert cfg.unicode_normalization is None


def test_clean_corpus_dedupes_and_reports():
    lines = ["आज मौसम अच्छा है", "आज  मौसम अच्छा है", "", "hello world english", "कल बारिश होगी"]
    out, st = clean_corpus(lines, "hi", CFG)
    assert out == ["आज मौसम अच्छा है", "कल बारिश होगी"]
    assert st["lines_in"] == 5 and st["lines_kept"] == 2
    assert st["dropped"] == {"duplicate": 1, "empty": 1, "wrong_script": 1}


def test_clean_corpus_empty_input():
    out, st = clean_corpus([], "hi", CFG)
    assert out == [] and st["lines_kept"] == 0


def test_script_ratio():
    assert script_ratio("आज", "hi") == 1.0
    assert script_ratio("abc", "hi") == 0.0
    assert script_ratio("123 ।", "hi") == 0.0  # no letters


def test_split_sentences():
    assert split_sentences("आज अच्छा है। कल बारिश थी। ठीक") == ["आज अच्छा है।", "कल बारिश थी।", "ठीक"]
