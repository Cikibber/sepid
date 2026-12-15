"""Phase 5: the full SepID pipeline (slide 9) plus one ablation.

sepid_full: centralize + CEEMDAN-Kurtosis (ceemdan_pre) -> STFT -> supervised NMF (nmf_baseline)
            -> Envelope Correlation Swap on the target mask (envelope_swap) -> iSTFT -> L2 normalization.
nmf_swap:   ablation, NMF + Envelope Swap without CEEMDAN, to isolate each stage's contribution.

Whitening (slides 3-4) is not in the slide 9 architecture and is not implemented here.
L2 normalization only rescales, so scale-invariant metrics (SI-SNR, BSS Eval SDR) do not change;
it exists to keep output loudness stable, as the slides describe.
"""
import logging

import numpy as np

import ceemdan_pre
import nmf_baseline
from envelope_swap import align_mask

PEAK_LIMIT = 0.99

log = logging.getLogger("sepid_pipeline")


def l2_normalize(est: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Scale est to the reference's L2 norm, capped so the peak never clips."""
    norm = np.linalg.norm(est)
    if norm == 0:
        return est.copy()
    out = est * (np.linalg.norm(reference) / norm)
    peak = np.abs(out).max()
    return out * (PEAK_LIMIT / peak) if peak > PEAK_LIMIT else out


def swap_mask(mask: np.ndarray, mix_mag: np.ndarray) -> np.ndarray:
    aligned, swaps = align_mask(mask, mix_mag)
    log.info("envelope swap: %d/%d bins (%.1f%%)", swaps.sum(), swaps.size, 100 * swaps.mean())
    return aligned


def _separate(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_bases, interferer_bases = nmf_baseline.trained_bases()
    return nmf_baseline.separate(signal, target_bases, list(interferer_bases), mask_fn=swap_mask)


def nmf_swap(mix: np.ndarray, target: np.ndarray, interference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """evaluate.METHODS signature; references ignored."""
    return _separate(mix)


def sepid_full(mix: np.ndarray, target: np.ndarray, interference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """evaluate.METHODS signature; references ignored. est_i is taken against the original mix."""
    est_t, _ = _separate(ceemdan_pre.preprocess(mix))
    est_i = mix - est_t  # before rescaling, so it is the true residual
    return l2_normalize(est_t, mix), est_i
