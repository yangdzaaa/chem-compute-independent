"""Numerics shared by local cosine search and Qdrant publication."""

import math
from collections.abc import Sequence


def unit_vector(values: Sequence[float]) -> list[float]:
    """Scale a finite nonzero vector before squaring or converting to float32."""
    scale = max(map(abs, values))
    scaled = [value / scale for value in values]
    length = math.hypot(*scaled)
    return [value / length for value in scaled]
