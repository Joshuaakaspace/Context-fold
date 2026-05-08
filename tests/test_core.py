import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_fold import ContextFolder


def test_first_occurrence_is_tagged_but_not_folded():
    folder = ContextFolder(min_tokens=5)
    payload = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    out, stats = folder.fold([payload])
    assert stats.blocks_folded == 0
    assert "[[ref:R1]]" in out[0]
    assert payload in out[0]


def test_second_occurrence_is_replaced_with_marker():
    folder = ContextFolder(min_tokens=5)
    payload = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    folder.fold([payload])
    out, stats = folder.fold([payload])
    assert stats.blocks_folded == 1
    assert out == ["[[ref:R1 previously shown]]"]


def test_unfold_restores_original():
    folder = ContextFolder(min_tokens=5)
    payload = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    folder.fold([payload])
    folded, _ = folder.fold([payload])
    restored = folder.unfold(folded)
    assert restored == [payload]


def test_short_blocks_are_left_alone():
    folder = ContextFolder(min_tokens=50)
    payload = "small block"
    out1, _ = folder.fold([payload])
    out2, stats = folder.fold([payload])
    assert out1 == [payload]
    assert out2 == [payload]
    assert stats.blocks_folded == 0


def test_token_savings_are_positive_on_repeats():
    folder = ContextFolder(min_tokens=10)
    long_block = "the quick brown fox jumps over the lazy dog. " * 40
    folder.fold([long_block])
    _, stats = folder.fold([long_block, long_block, long_block])
    assert stats.saved_tokens > 0
    assert stats.saved_fraction > 0.5


def test_lookup_returns_original():
    folder = ContextFolder(min_tokens=5)
    payload = "lookup test payload one two three four five six seven"
    folder.fold([payload])
    assert folder.lookup("R1") == payload
    assert folder.lookup("R999") is None


if __name__ == "__main__":
    test_first_occurrence_is_tagged_but_not_folded()
    test_second_occurrence_is_replaced_with_marker()
    test_unfold_restores_original()
    test_short_blocks_are_left_alone()
    test_token_savings_are_positive_on_repeats()
    test_lookup_returns_original()
    print("all tests passed")
