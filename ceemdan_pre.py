"""Phase 4 preprocessing: CEEMDAN + kurtosis-based IMF selection.

Pipeline (mirrors the original notebook join3audio.ipynb): centralize the mixture, decompose it
with CEEMDAN, keep only the IMFs whose Pearson kurtosis exceeds KURTOSIS_THRESHOLD (Gaussian = 3,
so impulsive / speech-like IMFs), sum them back into one signal. If no IMF passes, fall back to the
sum of all IMFs. Results are cached on disk because CEEMDAN is slow (~400-500 s per 5 s mixture at
TRIALS=50 on one core).

PyEMD's ceemdan() returns the IMFs *including* the residue as the last row, so imfs.sum(0) == x.
"""
import hashlib
import json
import logging
import os
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from PyEMD import CEEMDAN
from scipy.stats import kurtosis

import nmf_baseline
from make_mix import MIX_DIR

KURTOSIS_THRESHOLD = 3.5  # Pearson kurtosis (fisher=False); Gaussian = 3
TRIALS = 50
EPSILON = 0.005  # PyEMD default noise scale
SEED = 2026
CACHE_DIR = Path("data/cache/ceemdan")

log = logging.getLogger("ceemdan_pre")


def centralize(x: np.ndarray) -> np.ndarray:
    return x - x.mean()


def decompose(x: np.ndarray, trials: int = TRIALS) -> np.ndarray:
    """CEEMDAN IMFs (n_imf x len(x)), residue included as the last row. Reproducible (parallel=False)."""
    ceemdan = CEEMDAN(trials=trials, epsilon=EPSILON, parallel=False)
    ceemdan.noise_seed(SEED)
    return ceemdan.ceemdan(x)


def select_and_reconstruct(imfs: np.ndarray, threshold: float = KURTOSIS_THRESHOLD
                           ) -> tuple[np.ndarray, list[float], list[int]]:
    """Return (sum of IMFs with kurtosis > threshold, all kurtosis values, kept indices)."""
    kurt = [float(k) for k in kurtosis(imfs, axis=1, fisher=False)]
    kept = [i for i, k in enumerate(kurt) if k > threshold]
    if not kept:
        log.warning("no IMF exceeds kurtosis %.2f; falling back to the sum of all %d IMFs",
                    threshold, len(imfs))
        return imfs.sum(axis=0), kurt, kept
    return imfs[kept].sum(axis=0), kurt, kept


def cache_key(mix: np.ndarray) -> str:
    digest = hashlib.sha1(np.ascontiguousarray(mix, dtype=np.float64).tobytes()).hexdigest()
    return f"{digest}_t{TRIALS}_k{KURTOSIS_THRESHOLD}_s{SEED}"


def _preprocess_full(mix: np.ndarray) -> tuple[np.ndarray, list[float], list[int]]:
    path = CACHE_DIR / f"{cache_key(mix)}.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                return z["signal"], z["kurtosis"].tolist(), z["kept"].tolist()
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            log.warning("corrupt CEEMDAN cache %s, recomputing", path.name)
            path.unlink(missing_ok=True)
    log.warning("CEEMDAN cache MISS %s: computing (~minutes)", path.name)
    signal, kurt, kept = select_and_reconstruct(decompose(centralize(mix), TRIALS), KURTOSIS_THRESHOLD)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")  # write-then-rename so readers never see half a file
    np.savez(tmp, signal=signal, kurtosis=np.array(kurt), kept=np.array(kept, dtype=int))
    os.replace(tmp, path)
    return signal, kurt, kept


def preprocess(mix: np.ndarray) -> np.ndarray:
    return _preprocess_full(mix)[0]


def ceemdan_nmf(mix: np.ndarray, target: np.ndarray, interference: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """evaluate.METHODS signature, Baseline 2. Bases from nmf_baseline; est_i is taken against the ORIGINAL mix."""
    target_bases, interferer_bases = nmf_baseline.trained_bases()
    est_t, _ = nmf_baseline.separate(preprocess(mix), target_bases, list(interferer_bases))
    return est_t, mix - est_t


def process_one(path: Path) -> tuple[str, list[float], list[int]]:
    """Pool worker (top-level for Windows pickling): preprocess one mix.wav."""
    mix, _ = sf.read(path, dtype="float64")
    _, kurt, kept = _preprocess_full(mix)
    return path.parent.name, kurt, kept


def precompute_all(processes: int | None = None, mix_dir: Path | None = None) -> None:
    mix_dir = mix_dir or MIX_DIR
    meta_path = mix_dir / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing, run make_mix.py first")
    ids = [m["id"] for m in json.loads(meta_path.read_text())["mixtures"]]
    paths = [mix_dir / i / "mix.wav" for i in ids]
    processes = processes or max(1, (os.cpu_count() or 2) - 1)
    summary = {}
    with Pool(processes=processes) as pool:
        for mix_id, kurt, kept in pool.imap_unordered(process_one, paths):
            summary[mix_id] = {"kurtosis": kurt, "kept": kept}
            log.info("%s: kept IMFs %s, kurtosis %s", mix_id, kept, [round(k, 2) for k in kurt])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"summary_{mix_dir.name}.json").write_text(json.dumps(dict(sorted(summary.items())), indent=2))
    mean_kept = np.mean([len(v["kept"]) for v in summary.values()])
    log.info("%d mixtures, %.2f IMFs kept on average", len(summary), mean_kept)


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    precompute_all(mix_dir=Path(sys.argv[1]) if len(sys.argv) > 1 else MIX_DIR)
