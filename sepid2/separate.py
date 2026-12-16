"""Separate a 16 kHz mixture into 2-4 speakers with SepFormer (8 kHz).

2 speakers -> sepformer-wsj02mix, 3 -> sepformer-wsj03mix, 4 -> the 3-speaker model grown to 4
outputs (trained with sepid2.finetune --n-src 4). There is no English 4-speaker model, so
finetuned=False (and bisect=True) split 4 speakers by recursive bisection with the 2-speaker
model: the mix in two, then each half again.

finetuned=True (default) swaps in the SepFormer weights fine-tuned on IndoMix (Indonesian
Common Voice): FINETUNED_CKPT (2 speakers and every bisection pass), FINETUNED_CKPT3 and
FINETUNED_CKPT4. $SEPID_FINETUNED_CKPT, $SEPID_FINETUNED_CKPT3 and $SEPID_FINETUNED_CKPT4 override them.
finetuned=False keeps the English pretrained baselines for comparison.
"""
import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

SR_IN = 16000
SR_MODEL = 8000
MODEL_DIR = Path("pretrained_models")
SOURCES = {2: "speechbrain/sepformer-wsj02mix", 3: "speechbrain/sepformer-wsj03mix"}
SUPPORTED = (2, 3, 4)
MODEL_PEAK = 0.9  # every pass sees the same input level (bisection halves are quieter than the mix)
FINETUNED_CKPT = MODEL_DIR / "finetuned" / "ft2b_best.ckpt"  # model.mods.state_dict() of the 2-speaker model
FINETUNED_CKPT3 = MODEL_DIR / "finetuned" / "ft3_best.ckpt"  # same, for the 3-speaker model (wsj03mix)
FINETUNED_CKPT4 = MODEL_DIR / "finetuned" / "ft4_best.ckpt"  # same, for the 4-speaker model (ft3 grown to 4 outputs)
FINETUNED_CKPT_ENV = "SEPID_FINETUNED_CKPT"  # overrides FINETUNED_CKPT, e.g. to compare checkpoints in evaluations
FINETUNED_CKPT3_ENV = "SEPID_FINETUNED_CKPT3"  # overrides FINETUNED_CKPT3
FINETUNED_CKPT4_ENV = "SEPID_FINETUNED_CKPT4"  # overrides FINETUNED_CKPT4
log = logging.getLogger(__name__)


def finetuned_ckpt_path(n_src: int = 2) -> Path:
    """The fine-tuned checkpoint in use for n_src speakers: its env var if set, else the default (absolute)."""
    ckpts = {2: (FINETUNED_CKPT_ENV, FINETUNED_CKPT), 3: (FINETUNED_CKPT3_ENV, FINETUNED_CKPT3),
             4: (FINETUNED_CKPT4_ENV, FINETUNED_CKPT4)}
    if n_src not in ckpts:
        raise ValueError(f"no fine-tuned model for n_src={n_src}, only {sorted(ckpts)}")
    env, default = ckpts[n_src]
    return Path(os.environ.get(env) or default).expanduser().resolve()


def load_separator(n_src: int, finetuned: bool = False):
    """Download (first call) and load a SepFormer; finetuned=True loads finetuned_ckpt_path(n_src) on top.

    Cached once per (n_src, checkpoint path), however the arguments are spelled; changing the env var loads anew.
    """
    return _load_separator(int(n_src), finetuned_ckpt_path(int(n_src)) if finetuned else None)


@lru_cache(maxsize=None)
def _load_separator(n_src: int, ckpt: Path | None):
    """ckpt None = pretrained weights. COPY strategy: Windows symlinks need admin."""
    from speechbrain.inference.separation import SepformerSeparation
    from speechbrain.utils.fetching import LocalStrategy

    if ckpt is not None and not ckpt.is_file():
        raise FileNotFoundError(f"fine-tuned checkpoint missing: {ckpt} (use finetuned=False for the "
                                "pretrained baseline)")
    if n_src == 4:
        from sepid2.finetune import load_model  # grows the 3-speaker model to 4 outputs

        model = load_model(4, "cpu")
    else:
        source = SOURCES[n_src]
        model = SepformerSeparation.from_hparams(source, savedir=str(MODEL_DIR / source.split("/")[1]),
                                                 local_strategy=LocalStrategy.COPY)
    if ckpt is not None:
        model.mods.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        log.info("fine-tuned SepFormer: %s sha256=%s", ckpt, hashlib.sha256(ckpt.read_bytes()).hexdigest())
    return model


def _run(mix16: np.ndarray, n_src: int, finetuned: bool) -> np.ndarray:
    """One SepFormer pass at 8 kHz on peak-normalized input. Returns (n_src, len(mix16)) at 16 kHz, input level."""
    peak = float(np.abs(mix16).max())
    if peak == 0:
        return np.zeros((n_src, len(mix16)))
    gain = MODEL_PEAK / peak
    mix8 = resample_poly(mix16 * gain, SR_MODEL, SR_IN)
    with torch.no_grad():
        est8 = load_separator(n_src, finetuned).separate_batch(torch.tensor(mix8, dtype=torch.float32)[None])
    est8 = est8[0].T.numpy().astype(np.float64)
    out = np.zeros((n_src, len(mix16)))
    for k, e in enumerate(est8):
        up = resample_poly(e, SR_IN, SR_MODEL)[: len(mix16)]
        out[k, : len(up)] = up
    # SI-SNR training leaves the output gain (and sign) arbitrary: project each stream onto the mix to restore it.
    energy = (out ** 2).sum(axis=1)
    level = np.divide(out @ mix16, energy, out=np.zeros(n_src), where=energy > 0)
    return out * level[:, None]


def separate(mix16: np.ndarray, n_sources: int, finetuned: bool = True, bisect: bool = False) -> np.ndarray:
    """Split mix16 (mono, 16 kHz) into n_sources streams, shape (n_sources, len(mix16)). Order is arbitrary.

    finetuned picks the IndoMix fine-tuned weights (default) or the English pretrained baselines.
    bisect splits 4 speakers with the 2-speaker model (the method before ft4); other counts ignore it.
    """
    if n_sources not in SUPPORTED:
        raise ValueError(f"n_sources must be one of {SUPPORTED}, got {n_sources}")
    if n_sources == 4 and (bisect or not finetuned):
        return np.concatenate([_run(half, 2, finetuned) for half in _run(mix16, 2, finetuned)])
    return _run(mix16, n_sources, finetuned)
