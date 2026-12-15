"""Separate-then-Select: split the mixture, then label every stream with an enrolled speaker (or None)."""
import numpy as np

from sepid2.separate import separate
from sepid2.speakers import DEFAULT_THRESHOLD, label_streams


def separate_and_label(mix16: np.ndarray, profiles: dict[str, np.ndarray], n_sources: int,
                       threshold: float = DEFAULT_THRESHOLD) -> list[tuple[str | None, np.ndarray]]:
    """[(speaker name or None, 16 kHz stream), ...] for every separated stream."""
    streams = separate(mix16, n_sources)
    return list(zip(label_streams(streams, profiles, threshold), streams))
