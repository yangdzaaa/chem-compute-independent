"""Inclusive energy cutoffs within a single model or reference frame."""

from fractions import Fraction
from math import inf, nextafter


def within_energy_limit(value: float, anchor: float, tolerance: float) -> bool:
    """Accept the binary endpoint or the independently reported decimal endpoint."""
    if not tolerance:
        return value <= anchor
    if value <= anchor + tolerance:
        return True
    # Each round-trip decimal is below the next float. Skip exact arithmetic
    # for distant points; this upper bound never admits a point on its own.
    if value > nextafter(anchor, inf) + nextafter(tolerance, inf):
        return False
    return Fraction(str(value)) <= Fraction(str(anchor)) + Fraction(str(tolerance))
