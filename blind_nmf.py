"""Blind NMF separation: no speaker training data, NMF is learned on the mixture itself.

The mixture magnitude is factorised into N_COMPONENTS spectral bases W and activations H. The
open problem is the grouping (permutation/assignment) of components into N_SOURCES speakers
without labels. Two groupings are provided:

* group_mfcc_kmeans: the standard NMF clustering baseline (Spiertz & Gnann 2009): k-means on the
  MFCCs of the basis spectra.
* group_envelope: proposed. Components of one speaker switch on and off together (co-modulation),
  so their activation envelopes correlate; average-linkage clustering on 1 - correlation. This is the
  same principle as envelope-correlation permutation alignment (envelope_swap).

Four methods with the evaluate.METHODS-style signature fn(mix, refs) -> (N, len(mix)); refs are ignored.
"""
import logging

import librosa
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.cluster.vq import kmeans2
from scipy.fft import dct
from scipy.ndimage import uniform_filter1d
from scipy.spatial.distance import squareform

import ceemdan_pre
import envelope_swap
from nmf_baseline import nmf_kl, stft
from prepare_data import HOP, N_FFT, SR_OUT
from sepid_pipeline import l2_normalize

N_SOURCES = 4
N_COMPONENTS = 40  # total, learned on the mixture
N_ITER = 200
SEED = 2026
ENV_SMOOTH_FRAMES = 5  # moving-average smoothing of activations before correlation
N_MFCC = 13
N_MELS = 40
EPS = 1e-10

log = logging.getLogger("blind_nmf")


def factorize(mag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return nmf_kl(mag, n_components=N_COMPONENTS, n_iter=N_ITER, seed=SEED)


def _relabel(raw: np.ndarray) -> np.ndarray:
    return np.unique(raw, return_inverse=True)[1].astype(int)


def group_mfcc_kmeans(W: np.ndarray, H: np.ndarray, n_sources: int = N_SOURCES) -> np.ndarray:
    """Baseline: k-means on MFCCs (c1..c{N_MFCC-1}, c0 dropped = loudness) of each basis column."""
    mel = librosa.filters.mel(sr=SR_OUT, n_fft=N_FFT, n_mels=N_MELS)
    cepstra = dct(np.log(mel @ W + EPS), type=2, axis=0, norm="ortho")
    feats = cepstra[1:N_MFCC].T
    _, labels = kmeans2(feats, n_sources, minit="++", seed=SEED)
    return labels.astype(int)


def group_envelope(W: np.ndarray, H: np.ndarray, n_sources: int = N_SOURCES) -> np.ndarray:
    """Proposed: average-linkage clustering of components by activation-envelope correlation."""
    env = uniform_filter1d(H, size=ENV_SMOOTH_FRAMES, axis=1, mode="nearest")
    centred = env - env.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centred, axis=1)
    unit = centred / np.where(norm > EPS, norm, 1.0)[:, None]  # constant rows -> zero vector
    corr = unit @ unit.T  # constant rows correlate 0 with everything
    dist = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    tree = linkage(squareform((dist + dist.T) / 2, checks=False), method="average")
    return _relabel(fcluster(tree, t=n_sources, criterion="maxclust"))


def masks_from_labels(W: np.ndarray, H: np.ndarray, labels: np.ndarray, n_sources: int) -> np.ndarray:
    """Soft masks (n_sources, F, T) = group model / full model; an empty group gives a zero mask."""
    total = W @ H + EPS
    return np.stack([(W[:, labels == n] @ H[labels == n]) / total for n in range(n_sources)])


def _group(grouping: str, W: np.ndarray, H: np.ndarray, n_sources: int) -> np.ndarray:
    groupers = {"mfcc": group_mfcc_kmeans, "envelope": group_envelope}
    if grouping not in groupers:
        raise ValueError(f"grouping must be one of {sorted(groupers)}, got {grouping!r}")
    return groupers[grouping](W, H, n_sources)


def separate_blind(mix: np.ndarray, grouping: str, swap: bool, use_ceemdan: bool,
                   n_sources: int | None = None) -> np.ndarray:
    n_sources = N_SOURCES if n_sources is None else n_sources
    signal = ceemdan_pre.preprocess(mix) if use_ceemdan else mix - mix.mean()
    X = stft(signal)
    W, H = factorize(np.abs(X))
    labels = _group(grouping, W, H, n_sources)
    log.info("%s grouping, group sizes %s", grouping, np.bincount(labels, minlength=n_sources).tolist())
    masks = masks_from_labels(W, H, labels, n_sources)
    if swap:
        masks, _ = envelope_swap.align_masks_multi(masks, np.abs(X))  # lazy attribute lookup
    est = np.stack([librosa.istft(m * X, hop_length=HOP, n_fft=N_FFT, length=len(mix)) for m in masks])
    if use_ceemdan and swap:
        reference = mix / np.sqrt(n_sources)
        est = np.stack([l2_normalize(e, reference) for e in est])
    return est


def nmf_mfcc(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Baseline 1: blind NMF + MFCC k-means."""
    return separate_blind(mix, "mfcc", swap=False, use_ceemdan=False)


def ceemdan_nmf_mfcc(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Baseline 2: CEEMDAN preprocessing + blind NMF + MFCC k-means."""
    return separate_blind(mix, "mfcc", swap=False, use_ceemdan=True)


def nmf_envelope_swap(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Ablation: envelope grouping + envelope swap, no CEEMDAN."""
    return separate_blind(mix, "envelope", swap=True, use_ceemdan=False)


def sepid_blind(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Proposed: CEEMDAN + envelope grouping + envelope swap + L2 normalisation."""
    return separate_blind(mix, "envelope", swap=True, use_ceemdan=True)
