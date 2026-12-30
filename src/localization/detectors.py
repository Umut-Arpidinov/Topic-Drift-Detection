"""Sequence-level onset localization decoders and local boundary refinement."""
from __future__ import annotations

import math
from typing import Sequence


def decode_first_alarm(
    seq: Sequence[float],
    reference_chunks: int = 3,
    threshold: float = 0.5,
) -> tuple[int | None, float]:
    """Predict the first eligible chunk exceeding threshold (baseline rule)."""
    max_score = max(seq) if seq else 0.0
    for idx, val in enumerate(seq):
        if val >= threshold:
            return idx + reference_chunks, float(max_score)
    return None, float(max_score)


def decode_confirm_2(
    seq: Sequence[float],
    reference_chunks: int = 3,
    threshold: float = 0.5,
) -> tuple[int | None, float]:
    """Predict the start of the first two consecutive alarms."""
    flags = [1 if v >= threshold else 0 for v in seq]
    best_pair = max((flags[i] + flags[i + 1] for i in range(len(flags) - 1)), default=0)
    for i in range(len(flags) - 1):
        if flags[i] == 1 and flags[i + 1] == 1:
            return i + reference_chunks, float(best_pair)
    return None, float(best_pair)


def decode_confirm_2_tail(
    seq: Sequence[float],
    reference_chunks: int = 3,
    threshold: float = 0.5,
) -> tuple[int | None, float]:
    """Require 2 consecutive alarms, except a single alarm at the final chunk."""
    pred, score = decode_confirm_2(seq, reference_chunks=reference_chunks, threshold=threshold)
    if pred is not None:
        return pred, score
    if seq and seq[-1] >= threshold:
        return (len(seq) - 1) + reference_chunks, 1.5
    return None, float(score)


def decode_step_mle(
    seq: Sequence[float],
    reference_chunks: int = 3,
    threshold: float = 0.5,
    min_gain: float = 1.0,
) -> tuple[int | None, float]:
    """Zero-parameter persistent-drift MLE maximizing post-onset excess over threshold.

    For binary flags y in {0, 1} with threshold=0.5, maximizing
    sum_{i>=k} (y_i - 0.5) is identical to minimizing Hamming mismatch
    against [0...0, 1...1] relative to all-zero [0...0].
    """
    length = len(seq)
    if length == 0:
        return None, 0.0
    best_k: int | None = None
    best_gain = -math.inf
    running = 0.0
    # Backward suffix scan in O(L) time; earliest k on ties via >= check backward.
    for k in range(length - 1, -1, -1):
        running += 2.0 * (float(seq[k]) - threshold)
        if running >= best_gain:
            best_gain = running
            best_k = k
    if best_k is not None and best_gain >= min_gain:
        return best_k + reference_chunks, float(best_gain)
    return None, float(max(0.0, best_gain))


def decode_llr_step(
    llrs: Sequence[float],
    penalty: float = 0.0,
    reference_chunks: int = 3,
) -> tuple[int | None, float]:
    """Find optimal persistent change-point maximizing post-onset log-likelihood ratio."""
    length = len(llrs)
    if length == 0:
        return None, -penalty
    best_k: int | None = None
    best_llr = -math.inf
    running = 0.0
    for k in range(length - 1, -1, -1):
        running += float(llrs[k])
        if running >= best_llr:
            best_llr = running
            best_k = k
    margin = best_llr - penalty
    if best_k is not None and margin > 0.0:
        return best_k + reference_chunks, float(margin)
    return None, float(margin)


def bernoulli_llrs(
    binary_seq: Sequence[int],
    alpha: float,
    beta: float,
) -> list[float]:
    """Convert binary chunk flags into Bernoulli log-likelihood ratios log P(y|post)/P(y|pre)."""
    alpha = min(max(alpha, 1e-4), 1.0 - 1e-4)
    beta = min(max(beta, 1e-4), 1.0 - 1e-4)
    w1 = math.log(beta / alpha)
    w0 = math.log((1.0 - beta) / (1.0 - alpha))
    return [w1 if int(y) == 1 else w0 for y in binary_seq]


def refine_boundary_local(
    coarse_chunk: int | None,
    boundary_scores_by_chunk: dict[int, float],
    n_chunks: int,
    reference_chunks: int = 3,
    window: int = 3,
    min_improvement: float = 0.0,
) -> int | None:
    """Refine a coarse step-decoder boundary inside [coarse - window, coarse + window]."""
    if coarse_chunk is None:
        return None
    lo = max(reference_chunks, coarse_chunk - window)
    hi = min(n_chunks - 1, coarse_chunk + window)
    base_score = boundary_scores_by_chunk.get(coarse_chunk, -math.inf)
    best_chunk = coarse_chunk
    best_score = base_score + min_improvement
    for c in range(lo, hi + 1):
        s = boundary_scores_by_chunk.get(c, -math.inf)
        if s > best_score:
            best_score = s
            best_chunk = c
    return best_chunk
