import pytest

from src.data.splitting import assert_no_overlap, dedupe_key, split_lines

RATIOS = {"train": 0.7, "validation": 0.15, "test": 0.15}
LINES = [f"वाक्य संख्या {chr(0x0915 + i)}{chr(0x0915 + (i * 7) % 30)} यह एक उदाहरण है" for i in range(60)]


def test_deterministic():
    assert split_lines(LINES, RATIOS, 1) == split_lines(list(LINES), RATIOS, 1)


def test_seed_changes_assignment():
    assert split_lines(LINES, RATIOS, 1)["test"] != split_lines(LINES, RATIOS, 2)["test"]


def test_partition_complete_and_disjoint():
    s = split_lines(LINES, RATIOS, 7)
    assert sum(len(v) for v in s.values()) == len(LINES)
    assert sorted(sum(s.values(), [])) == sorted(LINES)
    assert_no_overlap(s)
    assert len(s["test"]) == round(60 * 0.15) and len(s["validation"]) == round(60 * 0.15)


def test_near_duplicates_stay_together():
    base = LINES[:30] + ["आज मौसम अच्छा है।", "आज मौसम अच्छा है !", "आज, मौसम अच्छा है"]
    s = split_lines(base, RATIOS, 3)
    homes = {name for name, ls in s.items() for l in ls if dedupe_key(l) == dedupe_key("आज मौसम अच्छा है")}
    assert len(homes) == 1


def test_overlap_detected():
    with pytest.raises(AssertionError):
        assert_no_overlap({"train": ["आज अच्छा है"], "test": ["आज अच्छा है।"]})


def test_too_few_lines():
    with pytest.raises(ValueError, match="need at least"):
        split_lines(LINES[:5], RATIOS)


def test_bad_ratios():
    with pytest.raises(ValueError):
        split_lines(LINES, {"train": 0.5, "validation": 0.5, "test": 0.5})
    with pytest.raises(ValueError):
        split_lines(LINES, {"train": 1.0})
