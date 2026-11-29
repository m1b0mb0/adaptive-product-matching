"""Research-only fusion of two rankings on a shared candidate pool."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite

from search_metrics import _positive_k, _validate_offer_ids


def _validate_pool(retrieval: Mapping[str, float], *orders: Sequence[str]) -> None:
    _validate_offer_ids(tuple(retrieval))
    if any(not isfinite(score) or not 0 < score <= 1 for score in retrieval.values()):
        raise ValueError("Retrieval scores must be finite and in (0, 1]")
    for order in orders:
        _validate_offer_ids(order)
        if retrieval.keys() != set(order):
            raise ValueError("Both rankings must contain the entire shared candidate pool")


def _weighted_order(
    retrieval: Mapping[str, float], renorm: Mapping[str, Fraction],
    ca_b10: Mapping[str, Fraction], alpha: Fraction,
) -> dict[str, tuple[Fraction, Fraction]]:
    if not isinstance(alpha, Fraction) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be a Fraction in [0, 1]")
    components = {offer: ((1 - alpha) * renorm[offer], alpha * ca_b10[offer]) for offer in retrieval}
    order = sorted(retrieval, key=lambda offer: (-sum(components[offer]), -retrieval[offer], offer))
    return {offer: components[offer] for offer in order}


def weighted_rrf(
    retrieval: Mapping[str, float], renorm: Sequence[str], ca_b10: Sequence[str],
    *, alpha: Fraction, k: int,
) -> dict[str, tuple[Fraction, Fraction]]:
    """Return ordered candidate IDs and their two exact weighted contributions."""
    k = _positive_k(k, "RRF k")
    _validate_pool(retrieval, renorm, ca_b10)
    left = {offer: Fraction(1, k + rank) for rank, offer in enumerate(renorm, 1)}
    right = {offer: Fraction(1, k + rank) for rank, offer in enumerate(ca_b10, 1)}
    return _weighted_order(retrieval, left, right, alpha)


def _minmax(scores: Mapping[str, float]) -> dict[str, Fraction]:
    if not scores:
        return {}
    if any(not isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError("Base scores must be finite and in [0, 1]")
    values = {offer: Fraction(score) for offer, score in scores.items()}
    low, high = min(values.values()), max(values.values())
    if low == high:
        return dict.fromkeys(values, Fraction())
    return {offer: (score - low) / (high - low) for offer, score in values.items()}


def weighted_score_fusion(
    retrieval: Mapping[str, float], renorm: Mapping[str, float], ca_b10: Mapping[str, float],
    *, alpha: Fraction,
) -> dict[str, tuple[Fraction, Fraction]]:
    """Use within-pool min–max scaling of the saved binary float scores."""
    _validate_pool(retrieval, tuple(renorm), tuple(ca_b10))
    return _weighted_order(retrieval, _minmax(renorm), _minmax(ca_b10), alpha)
