"""Phase 2: evaluation harness + dataset validation gate.

Scores every mixture in data/mixtures/ with SDR/SIR/SAR (mir_eval BSS Eval) and SI-SNR for
the target source. Two reference "methods" bracket what any separator can score:
  mixture    - lower bound: the unprocessed mix used as the estimate
  oracle_irm - upper bound: ideal ratio mask built from the true sources
The gate passes only if the bounds behave as theory says; then the data and metric code
are trustworthy and Phase 3+ results land in a meaningful range.

Add a separator later by adding an entry to METHODS: fn(mix, target, interference) -> (est_target, est_interf).
Run: python evaluate.py   (after make_mix.py)
"""
import csv
import json
import logging
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import soundfile as sf

import ceemdan_pre
import nmf_baseline
import sepid_pipeline
from make_mix import MIX_DIR
from prepare_data import HOP, N_FFT

EPS = 1e-12
GATE_ORACLE_MIN_SDR = 10.0  # oracle mask must reach at least this mean SDR (dB)
GATE_MIX_SISNR_TOL = 1.0  # mixture SI-SNR must equal the designed SIR within this (dB)
GATE_MIN_HEADROOM = 10.0  # oracle minus mixture mean SDR (dB)
RESULTS_CSV = MIX_DIR / "results.csv"

log = logging.getLogger("evaluate")


def si_snr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SNR in dB (zero-mean, projection of est onto ref)."""
    est, ref = est - est.mean(), ref - ref.mean()
    s_target = (np.dot(est, ref) / (np.dot(ref, ref) + EPS)) * ref
    e_noise = est - s_target
    return float(10 * np.log10((np.sum(s_target ** 2) + EPS) / (np.sum(e_noise ** 2) + EPS)))


def oracle_irm(mix: np.ndarray, target: np.ndarray, interference: np.ndarray) -> np.ndarray:
    """Target estimate from the ideal ratio mask sqrt(|S|^2 / (|S|^2 + |N|^2)) applied to the mix."""
    stft = lambda x: librosa.stft(x, n_fft=N_FFT, hop_length=HOP)  # noqa: E731
    ps, pn = np.abs(stft(target)) ** 2, np.abs(stft(interference)) ** 2
    mask = np.sqrt(ps / (ps + pn + EPS))
    return librosa.istft(mask * stft(mix), hop_length=HOP, n_fft=N_FFT, length=len(mix))


def mixture_bound(mix, target, interference):
    return mix, mix


def oracle_bound(mix, target, interference):
    est = oracle_irm(mix, target, interference)
    return est, mix - est


METHODS = {
    "mixture": mixture_bound,                      # lower bound
    "nmf_supervised": nmf_baseline.separate_mix,   # Baseline 1: NMF only
    "ceemdan_nmf": ceemdan_pre.ceemdan_nmf,        # Baseline 2: CEEMDAN-Kurtosis + NMF
    "nmf_swap": sepid_pipeline.nmf_swap,           # ablation: NMF + Envelope Swap, no CEEMDAN
    "sepid_full": sepid_pipeline.sepid_full,       # proposed SepID pipeline
    "oracle_irm": oracle_bound,                    # upper bound (ratio masks)
}


def target_metrics(est_t: np.ndarray, est_i: np.ndarray, target: np.ndarray, interference: np.ndarray) -> dict:
    # ponytail: mir_eval.separation is deprecated (removed in 0.9); pinned <0.9 in requirements.txt.
    # Migrate to sigsep-museval if the pin ever becomes a problem.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        sdr, sir, sar, _ = mir_eval.separation.bss_eval_sources(
            np.stack([target, interference]), np.stack([est_t, est_i]), compute_permutation=False)
    return {"sdr": float(sdr[0]), "sir": float(sir[0]), "sar": float(sar[0]), "si_snr": si_snr(est_t, target)}


def load(mix_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(sf.read(mix_dir / f"{n}.wav", dtype="float64")[0] for n in ("mix", "target", "interference"))


def score_all(meta: dict) -> list[dict]:
    rows = []
    for m in meta["mixtures"]:
        mix, tgt, itf = load(MIX_DIR / m["id"])
        for name, fn in METHODS.items():
            est_t, est_i = fn(mix, tgt, itf)
            rows.append({"id": m["id"], "sir_db": m["sir_db"], "method": name, **target_metrics(est_t, est_i, tgt, itf)})
        log.info("scored %s (SIR %+.0f dB)", m["id"], m["sir_db"])
    return rows


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["sir_db"])].append(r)
    log.info("\n%-15s %6s %3s  %-14s %-14s %-14s %-14s", "method", "SIR_in", "n", "SDR", "SIR", "SAR", "SI-SNR")
    summary = {}
    for (method, sir), g in sorted(groups.items()):
        stats = {k: (np.mean([r[k] for r in g]), np.std([r[k] for r in g])) for k in ("sdr", "sir", "sar", "si_snr")}
        summary[(method, sir)] = stats
        log.info("%-15s %+6.0f %3d  %s", method, sir, len(g),
                 " ".join(f"{mu:6.2f} ± {sd:4.2f} " for mu, sd in stats.values()))
    return summary


def gate(rows: list[dict]) -> bool:
    by = lambda method: [r for r in rows if r["method"] == method]  # noqa: E731
    oracle_sdr = np.mean([r["sdr"] for r in by("oracle_irm")])
    mix_sdr = np.mean([r["sdr"] for r in by("mixture")])
    worst_sisnr_err = max(abs(r["si_snr"] - r["sir_db"]) for r in by("mixture"))
    checks = [
        (f"oracle IRM mean SDR {oracle_sdr:.2f} dB >= {GATE_ORACLE_MIN_SDR}", oracle_sdr >= GATE_ORACLE_MIN_SDR),
        (f"mixture SI-SNR matches designed SIR (worst error {worst_sisnr_err:.2f} dB <= {GATE_MIX_SISNR_TOL})",
         worst_sisnr_err <= GATE_MIX_SISNR_TOL),
        (f"headroom oracle-mixture {oracle_sdr - mix_sdr:.2f} dB >= {GATE_MIN_HEADROOM}",
         oracle_sdr - mix_sdr >= GATE_MIN_HEADROOM),
    ]
    log.info("\nDataset validation gate:")
    for text, ok in checks:
        log.info("  [%s] %s", "PASS" if ok else "FAIL", text)
    return all(ok for _, ok in checks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta_path = MIX_DIR / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing, run make_mix.py first")
    rows = score_all(json.loads(meta_path.read_text()))
    with RESULTS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    ok = gate(rows)
    log.info("\nresults: %s\nGATE: %s", RESULTS_CSV, "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
