"""Levenshtein-based CER/WER for CTC sequence evaluation."""

from __future__ import annotations

from typing import Sequence


def edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Compute Levenshtein distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, start=1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def character_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Mean character edit distance divided by reference length."""
    if not references:
        return 0.0
    total_distance = 0
    total_chars = 0
    for reference, hypothesis in zip(references, hypotheses):
        total_distance += edit_distance(list(reference), list(hypothesis))
        total_chars += len(reference)
    return total_distance / max(total_chars, 1)


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Mean word edit distance divided by reference word count."""
    if not references:
        return 0.0
    total_distance = 0
    total_words = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        total_distance += edit_distance(ref_words, hyp_words)
        total_words += len(ref_words)
    return total_distance / max(total_words, 1)
