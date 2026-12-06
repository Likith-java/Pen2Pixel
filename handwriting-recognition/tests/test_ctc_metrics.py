"""Tests for CTC evaluation metrics."""

from __future__ import annotations

from evaluation.ctc_metrics import (
    character_error_rate,
    edit_operations,
    exact_match_rate,
    word_error_rate,
)


def test_edit_operations_substitution_deletion_insertion() -> None:
    assert edit_operations("ABC", "ABD") == {"substitutions": 1, "deletions": 0, "insertions": 0}
    assert edit_operations("ABC", "AB") == {"substitutions": 0, "deletions": 1, "insertions": 0}
    assert edit_operations("AB", "ABC") == {"substitutions": 0, "deletions": 0, "insertions": 1}


def test_rates_on_known_pairs() -> None:
    references = ["ABC", "AB"]
    hypotheses = ["ABD", "AB"]
    assert character_error_rate(references, hypotheses) == 0.2
    assert word_error_rate(["one two"], ["one two"]) == 0.0
    assert exact_match_rate(references, hypotheses) == 0.5
