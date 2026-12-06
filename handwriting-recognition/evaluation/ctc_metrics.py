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


def edit_operations(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, int]:
    """Count substitutions, deletions and insertions for one aligned pair."""
    ref, hyp = list(reference), list(hypothesis)
    rows = len(ref) + 1
    cols = len(hyp) + 1
    distance = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        distance[i][0] = i
    for j in range(cols):
        distance[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            distance[i][j] = min(distance[i - 1][j] + 1, distance[i][j - 1] + 1, distance[i - 1][j - 1] + cost)

    counts = {"substitutions": 0, "deletions": 0, "insertions": 0}
    i, j = len(ref), len(hyp)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and distance[i][j] == distance[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                counts["substitutions"] += 1
            i -= 1
            j -= 1
        elif i > 0 and distance[i][j] == distance[i - 1][j] + 1:
            counts["deletions"] += 1
            i -= 1
        else:
            counts["insertions"] += 1
            j -= 1
    return counts


def exact_match_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Fraction of pairs whose normalized strings match exactly."""
    if not references:
        return 0.0
    matches = sum(1 for ref, hyp in zip(references, hypotheses) if ref == hyp)
    return matches / len(references)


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
