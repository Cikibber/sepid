"""Speaker profiles (ECAPA-TDNN, VoxCeleb) and one-to-one matching of separated streams to profiles."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_DIR = Path("pretrained_models")
DEFAULT_THRESHOLD = 0.3  # cosine; below this a stream counts as an unknown voice. Tune on held-out data.
MIN_MARGIN = 0.1  # cosine lead over the best other profile; below this the label is "not sure" (checked on the valid benchmark)


@lru_cache(maxsize=1)
def load_encoder():
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    return EncoderClassifier.from_hparams(MODEL_SOURCE, savedir=str(MODEL_DIR / MODEL_SOURCE.split("/")[1]),
                                          local_strategy=LocalStrategy.COPY)


def embed(x16: np.ndarray) -> np.ndarray:
    """Unit-length speaker embedding of a 16 kHz mono signal."""
    with torch.no_grad():
        e = load_encoder().encode_batch(torch.tensor(x16, dtype=torch.float32)[None]).squeeze().numpy()
    norm = np.linalg.norm(e)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("no usable speaker embedding: signal is silent or invalid")
    return e / norm


def enroll(recordings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """One profile per speaker from an enrollment recording (5-30 s of that speaker alone)."""
    return {name: embed(x) for name, x in recordings.items()}


def assign(stream_embeddings: np.ndarray, profiles: dict[str, np.ndarray],
           threshold: float = DEFAULT_THRESHOLD) -> list[str | None]:
    """Label each stream with a profile name (one-to-one, max total cosine) or None if below threshold."""
    names = list(profiles)
    sims = stream_embeddings @ np.stack([profiles[n] for n in names]).T  # (streams, speakers)
    labels: list[str | None] = [None] * len(stream_embeddings)
    for i, j in zip(*linear_sum_assignment(-sims)):
        if sims[i, j] >= threshold:
            labels[i] = names[j]
    return labels


def runner_up(embedding: np.ndarray, profiles: dict[str, np.ndarray],
              label: str | None) -> tuple[str | None, float | None]:
    """(best other profile, label's cosine minus that profile's). (None, None) without a label or a rival."""
    others = {n: float(embedding @ p) for n, p in profiles.items() if n != label}
    if label is None or not others:
        return None, None
    rival = max(others, key=others.get)
    return rival, float(embedding @ profiles[label]) - others[rival]


def label_streams(streams: np.ndarray, profiles: dict[str, np.ndarray],
                  threshold: float = DEFAULT_THRESHOLD) -> list[str | None]:
    """Embed and assign every stream; a stream with no usable embedding (silent) gets None."""
    dim = len(next(iter(profiles.values())))
    embs, ok = [], []
    for x in streams:
        try:
            embs.append(embed(x))
            ok.append(True)
        except ValueError:
            embs.append(np.zeros(dim))
            ok.append(False)
    labels = assign(np.stack(embs), {k: v for k, v in profiles.items()}, threshold)
    return [lab if good else None for lab, good in zip(labels, ok)]
