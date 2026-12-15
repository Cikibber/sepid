"""Phase 5: Envelope Correlation Swap (permutation alignment of a soft mask, per frequency bin).

Adopted from frequency-domain blind speech separation (Murata/Ikeda/Ziehe 2001; Sawada et al.):
speech is co-modulated across frequency, so a source's amplitude envelope at bin f correlates with
that same source's envelope at neighbouring bins. If at bin f the target estimate correlates better
with the interference estimate's neighbours than with its own, the two are swapped at that bin.

align_mask() is the single entry point: it takes the target soft mask (freq, frames) and the
mixture magnitude, and returns the aligned mask plus the bins that were swapped.
"""
import itertools
import logging

import numpy as np

NEIGHBORS = 3    # bins each side used for the reference envelope (documented default, not tuned)
MIN_GAIN = 0.0   # swap only if the swapped score beats the current score by more than this
MAX_PASSES = 3   # swapping changes the references, so repeat until stable (or this many times)
EPS = 1e-12
MAX_SOURCES = 5  # N! permutations are scored per bin; 5! = 120 is the sane ceiling
COMPRESSION = 0.5  # magnitude ** 0.5 before z-scoring

log = logging.getLogger("envelope_swap")


def _zscore(x: np.ndarray) -> np.ndarray:
    """Z-score each row over time; zero-variance rows become all zeros (no NaN)."""
    centered = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.where(std > EPS, centered / np.maximum(std, EPS), 0.0)


def envelopes(mag: np.ndarray) -> np.ndarray:
    """Per-bin envelope: z-score over time of the power-compressed magnitude (mag ** 0.5).

    Compression stops a few loud frames from dominating the Pearson correlation (speech
    magnitudes are heavy-tailed) while, unlike log, it stays finite and smooth at zero, so
    silent/masked-out frames need no flooring. Z-scoring removes per-bin level, so only the
    temporal shape is compared. Zero-variance bins (e.g. all-zero rows) map to zeros.
    """
    return _zscore(np.power(np.maximum(mag, 0.0), COMPRESSION))


def reference_envelopes(env: np.ndarray, neighbors: int = NEIGHBORS) -> np.ndarray:
    """Mean envelope of the +-`neighbors` bins around each bin, excluding the bin itself.

    Edge bins average whatever neighbours exist; with a single bin the reference is zeros.
    """
    n_bins = env.shape[0]
    csum = np.vstack([np.zeros((1, env.shape[1])), np.cumsum(env, axis=0)])
    idx = np.arange(n_bins)
    lo, hi = np.maximum(idx - neighbors, 0), np.minimum(idx + neighbors, n_bins - 1) + 1
    window_sum = csum[hi] - csum[lo] - env
    count = (hi - lo - 1)[:, None]
    return window_sum / np.maximum(count, 1)


def _corr(env: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Pearson correlation over time per bin; env is already z-scored, ref is re-normalized."""
    return (env * _zscore(ref)).mean(axis=1)


def find_swaps(target_mag: np.ndarray, interf_mag: np.ndarray, neighbors: int = NEIGHBORS,
               min_gain: float = MIN_GAIN) -> np.ndarray:
    """Bool (F,): True where corr(T,refT)+corr(I,refI) < corr(T,refI)+corr(I,refT) - min_gain."""
    t_env, i_env = envelopes(target_mag), envelopes(interf_mag)
    t_ref = reference_envelopes(t_env, neighbors)
    i_ref = reference_envelopes(i_env, neighbors)
    keep = _corr(t_env, t_ref) + _corr(i_env, i_ref)
    swap = _corr(t_env, i_ref) + _corr(i_env, t_ref)
    return keep < swap - min_gain


def apply_swaps(mask: np.ndarray, swaps: np.ndarray) -> np.ndarray:
    """New mask with rows flipped to 1 - mask where swaps is True (input is not mutated)."""
    return np.where(swaps[:, None], 1.0 - mask, mask)


def align_mask(mask: np.ndarray, mix_mag: np.ndarray, neighbors: int = NEIGHBORS
               ) -> tuple[np.ndarray, np.ndarray]:
    """Return (aligned_mask, swaps); swaps marks bins whose net result differs from the input.

    Each pass re-estimates T = mask*mix and I = (1-mask)*mix, finds swaps and applies them;
    stops when a pass swaps nothing or after MAX_PASSES.
    """
    current = mask
    for n_pass in range(MAX_PASSES):
        swaps = find_swaps(current * mix_mag, (1.0 - current) * mix_mag, neighbors)
        if not swaps.any():
            break
        log.debug("pass %d: swapped %d bins", n_pass + 1, int(swaps.sum()))
        current = apply_swaps(current, swaps)
    net = ~np.isclose(current, mask).all(axis=1)
    return current, net


def _multi_pass(masks: np.ndarray, mix_mag: np.ndarray, perms: np.ndarray, neighbors: int,
                min_gain: float) -> tuple[np.ndarray, bool]:
    """One pass: best permutation per bin from the N x N correlation matrix C[f, i, n]."""
    n_src, n_bins, n_frames = masks.shape
    env = envelopes((masks * mix_mag).reshape(n_src * n_bins, n_frames)).reshape(masks.shape)
    ref = np.stack([_zscore(reference_envelopes(env[n], neighbors)) for n in range(n_src)])
    corr = np.einsum("ift,nft->fin", env, ref) / n_frames
    # score[f, k] = sum_n corr[f, perms[k, n], n]; perms[0] is the identity
    scores = corr[:, perms, np.arange(n_src)].sum(axis=2)
    best = scores.argmax(axis=1)
    best = np.where(scores[np.arange(n_bins), best] > scores[:, 0] + min_gain, best, 0)
    if not best.any():
        return masks, False
    take = perms[best].T[:, :, None]  # (N, F, 1): slot n takes estimate perms[best[f], n]
    return np.take_along_axis(masks, take, axis=0), True


def align_masks_multi(masks: np.ndarray, mix_mag: np.ndarray, neighbors: int = NEIGHBORS,
                      min_gain: float = MIN_GAIN) -> tuple[np.ndarray, int]:
    """N-source permutation alignment of (N, F, T) soft masks; returns (aligned, n_swapped).

    Per bin, picks the permutation of sources maximizing the summed envelope correlation with the
    neighbour-bin references, keeping identity unless it is beaten by more than `min_gain`.
    Repeats up to MAX_PASSES; n_swapped counts bins whose final masks differ from the input.
    """
    n_src = masks.shape[0]
    if n_src > MAX_SOURCES:
        raise ValueError(f"at most {MAX_SOURCES} sources supported (got {n_src}): N! explodes")
    perms = np.array(list(itertools.permutations(range(n_src))))  # row 0 = identity
    current = masks
    for n_pass in range(MAX_PASSES):
        current, changed = _multi_pass(current, mix_mag, perms, neighbors, min_gain)
        if not changed:
            break
        log.debug("multi pass %d changed bins", n_pass + 1)
    n_swapped = int((~np.isclose(current, masks).all(axis=(0, 2))).sum())
    return current, n_swapped
