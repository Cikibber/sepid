"""Phase 3, Baseline 1: supervised NMF separation.

Training: each speaker's training audio (data/train/, from make_mix.py) -> magnitude spectrogram
-> KL-divergence NMF -> a dictionary of basis spectra W_s (freq x K).
Separation: stack all speakers' bases, keep them fixed, solve only the activations H on the
mixture, then mask the mixture STFT with the target's share  W_t H_t / (W H)  and invert.

Assumption to state in the write-up: closed set. The interferers' voices are known in advance
(their training audio is used). This is the standard supervised-NMF setting.
"""
import logging
from collections.abc import Callable
from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf

from make_mix import TRAIN_DIR
from prepare_data import HOP, N_FFT, TARGET_SPEAKER

N_COMPONENTS = 32  # basis spectra per speaker
TRAIN_ITER = 200
SEPARATE_ITER = 100
SEED = 2026
EPS = 1e-10

log = logging.getLogger("nmf_baseline")


def stft(x: np.ndarray) -> np.ndarray:
    return librosa.stft(x, n_fft=N_FFT, hop_length=HOP)


def nmf_kl(V: np.ndarray, n_components: int = N_COMPONENTS, n_iter: int = TRAIN_ITER,
           W: np.ndarray | None = None, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """KL-divergence NMF  V ~= W H  by multiplicative updates (Lee & Seung 2001).

    If W is given it stays fixed and only H is learned.
    """
    rng = np.random.default_rng(seed)
    learn_w = W is None
    W = rng.random((V.shape[0], n_components)) + EPS if learn_w else W
    H = rng.random((W.shape[1], V.shape[1])) + EPS
    for _ in range(n_iter):
        H = H * (W.T @ (V / (W @ H + EPS))) / (W.sum(axis=0)[:, None] + EPS)  # W^T 1 == column sums
        if learn_w:
            W = W * ((V / (W @ H + EPS)) @ H.T) / (H.sum(axis=1)[None, :] + EPS)  # 1 H^T == row sums
            norm = W.sum(axis=0, keepdims=True) + EPS  # unit-sum columns; scale moves into H
            W, H = W / norm, H * norm.T
    return W, H


def learn_bases(x: np.ndarray, n_components: int = N_COMPONENTS) -> np.ndarray:
    W, _ = nmf_kl(np.abs(stft(x)), n_components=n_components)
    return W


MaskFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def separate(mix: np.ndarray, target_bases: np.ndarray, interferer_bases: list[np.ndarray],
             mask_fn: MaskFn | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (target_estimate, interference_estimate); they sum exactly to mix.

    mask_fn(mask, mix_mag) -> mask lets a later stage (e.g. Envelope Swap) correct the target mask.
    """
    X = stft(mix)
    W = np.hstack([target_bases, *interferer_bases])
    _, H = nmf_kl(np.abs(X), W=W, n_iter=SEPARATE_ITER)
    k = target_bases.shape[1]
    mask = (target_bases @ H[:k]) / (W @ H + EPS)
    if mask_fn is not None:
        mask = mask_fn(mask, np.abs(X))
    est_t = librosa.istft(mask * X, hop_length=HOP, n_fft=N_FFT, length=len(mix))
    return est_t, mix - est_t


@lru_cache(maxsize=1)  # trains once per process; call trained_bases.cache_clear() after changing settings
def trained_bases() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    files = sorted(TRAIN_DIR.glob("*.wav"))
    if not any(f.stem == TARGET_SPEAKER for f in files):
        raise SystemExit(f"{TRAIN_DIR}/{TARGET_SPEAKER}.wav missing, run make_mix.py first")
    bases = {f.stem: learn_bases(sf.read(f, dtype="float64")[0]) for f in files}
    target = bases.pop(TARGET_SPEAKER)
    log.info("NMF bases: target %s, interferers %s (%d each)", TARGET_SPEAKER, sorted(bases), N_COMPONENTS)
    return target, tuple(bases.values())


def separate_mix(mix: np.ndarray, target: np.ndarray, interference: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """evaluate.METHODS signature. The references are ignored: this is a blind method."""
    target_bases, interferer_bases = trained_bases()
    return separate(mix, target_bases, list(interferer_bases))
