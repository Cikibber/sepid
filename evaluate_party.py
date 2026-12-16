"""Option B evaluation: separate ALL 4 speakers and score every one of them.

Blind methods output sources in an arbitrary order, so each mixture is scored with BSS Eval's
best permutation (estimate <-> speaker matching) before SDR/SIR/SAR/SI-SNR are computed per speaker.

Methods (slide 12 mapping):
  mixture             lower bound (the mix itself as every estimate)
  nmf_mfcc            Baseline 1: blind NMF + standard MFCC k-means grouping
  ceemdan_nmf_mfcc    Baseline 2: CEEMDAN-Kurtosis + Baseline 1
  nmf_envelope_swap   ablation: envelope-correlation grouping + 4-source Envelope Swap, no CEEMDAN
  sepid_blind         proposed SepID: CEEMDAN + envelope grouping + Envelope Swap + L2
  supervised_nmf      reference (Option A): speakers' bases learned from their own training audio
  sepformer3          v2: pretrained SepFormer (3 sources) + ECAPA labels; the 4th speaker gets silence
  sepformer_bisect    v2: pretrained SepFormer (2 sources) applied twice (2 -> 4) + ECAPA labels
  sepformer_bisect_ft v2: as sepformer_bisect, with the 2-source model fine-tuned on IndoMix
  oracle_irm          upper bound for ratio masks

v2 methods return streams ordered by their ECAPA label (row j = "ECAPA says speakers[j]"). Selection
accuracy (claim C3) checks that label against the stream's true owner, found by one-to-one SI-SNR
matching of non-silent streams to references (independent of BSS Eval's SIR permutation).

Run: python evaluate_party.py   (after make_mix_party.py and `python ceemdan_pre.py data/party`)
"""
import csv
import json
import logging
import os
import warnings
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment

import blind_nmf
import ceemdan_pre
import nmf_baseline
from evaluate import si_snr
from make_mix import TRAIN_DIR
from make_mix_party import PARTY_DIR
from prepare_data import HOP, N_FFT, SR_OUT
import sepid2.separate
import sepid2.speakers
from sepid2.separate import separate
from sepid2.speakers import enroll, label_streams

RESULTS_CSV = PARTY_DIR / "results.csv"
RESULTS_MD = PARTY_DIR / "results.md"
LISTEN_DIR = Path("data/party_listening")
LISTEN_PEAK = 0.9
PROCESSES = max(1, min(12, (os.cpu_count() or 2) - 1))
N_BOOT = 2000
SEED = 2027
EPS = 1e-12
BASELINE = "nmf_mfcc"
PROPOSED = "sepid_blind"
ENROLL_S = 10.0  # enrollment = first 10 s of each speaker's TRAIN audio (other sessions than the test one)
LABELED_METHODS = ("sepformer3", "sepformer_bisect", "sepformer_bisect_ft")
TORCH_PROCESSES = 4  # each worker holds 3 SepFormers (2spk pre/ft, 3spk) + ECAPA (~0.75 GB): cap RAM use
SELECTION_MIN_SI_SNR = 0.0  # also report accuracy only on streams separated well enough to identify

log = logging.getLogger("evaluate_party")


def stft(x: np.ndarray) -> np.ndarray:
    return librosa.stft(x, n_fft=N_FFT, hop_length=HOP)


def masks_to_signals(masks: np.ndarray, X: np.ndarray, length: int) -> np.ndarray:
    return np.stack([librosa.istft(m * X, hop_length=HOP, n_fft=N_FFT, length=length) for m in masks])


def oracle_irm_multi(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Ideal ratio mask per speaker: sqrt(|S_n|^2 / sum_k |S_k|^2), applied to the mix."""
    power = np.stack([np.abs(stft(r)) ** 2 for r in refs])
    return masks_to_signals(np.sqrt(power / (power.sum(0) + EPS)), stft(mix), len(mix))


def mixture_bound(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    return np.tile(mix, (len(refs), 1))


def oracle_bound(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    return oracle_irm_multi(mix, refs)


@lru_cache(maxsize=1)
def speaker_bases(speakers: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    return tuple(nmf_baseline.learn_bases(sf.read(TRAIN_DIR / f"{s}.wav", dtype="float64")[0]) for s in speakers)


def supervised_nmf(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Option A reference: known speakers. refs only supply the speaker count; bases come from data/train."""
    bases = speaker_bases(tuple(json.loads((PARTY_DIR / "meta.json").read_text())["speakers"]))
    X = stft(mix)
    W = np.hstack(bases)
    _, H = nmf_baseline.nmf_kl(np.abs(X), W=W, n_iter=nmf_baseline.SEPARATE_ITER)
    labels = np.repeat(np.arange(len(bases)), [b.shape[1] for b in bases])
    return masks_to_signals(blind_nmf.masks_from_labels(W, H, labels, len(bases)), X, len(mix))


@lru_cache(maxsize=1)
def speaker_profiles(speakers: tuple[str, ...]) -> dict[str, np.ndarray]:
    n = int(ENROLL_S * SR_OUT)
    return enroll({s: sf.read(TRAIN_DIR / f"{s}.wav", dtype="float64")[0][:n] for s in speakers})


def order_by_profile(streams: np.ndarray, profiles: dict[str, np.ndarray], speakers: list[str]) -> np.ndarray:
    """Row j = the stream ECAPA labels as speakers[j] (forced one-to-one); unmatched speakers get silence."""
    labels = label_streams(streams, profiles, threshold=-1.0)
    out = np.zeros((len(speakers), streams.shape[1]))
    for label, x in zip(labels, streams):
        if label is not None:
            out[speakers.index(label)] = x
    return out


def _party_speakers() -> list[str]:
    return json.loads((PARTY_DIR / "meta.json").read_text())["speakers"]


def sepformer3(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    speakers = _party_speakers()
    return order_by_profile(separate(mix, 3, finetuned=False), speaker_profiles(tuple(speakers)), speakers)


def _bisect(mix: np.ndarray, finetuned: bool) -> np.ndarray:
    speakers = _party_speakers()
    return order_by_profile(separate(mix, 4, finetuned=finetuned, bisect=True), speaker_profiles(tuple(speakers)), speakers)


def sepformer_bisect(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Baseline: English pretrained wsj02mix weights."""
    return _bisect(mix, finetuned=False)


def sepformer_bisect_ft(mix: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """wsj02mix fine-tuned on IndoMix (sepid2.separate.finetuned_ckpt_path(): $SEPID_FINETUNED_CKPT or the default)."""
    return _bisect(mix, finetuned=True)


def label_truth(ests: np.ndarray, refs: np.ndarray) -> tuple[list[int | None], list[float | None]]:
    """True owner of each estimate row (one-to-one max SI-SNR over non-silent rows) and its SI-SNR."""
    live = [i for i, e in enumerate(ests) if np.any(e)]
    owner: list[int | None] = [None] * len(ests)
    quality: list[float | None] = [None] * len(ests)
    if not live:
        return owner, quality
    m = np.array([[si_snr(ests[i], r) for r in refs] for i in live])
    for a, b in zip(*linear_sum_assignment(-m)):
        owner[live[a]], quality[live[a]] = int(b), float(m[a, b])
    return owner, quality


def selection_accuracy(rows: list[dict], method: str, min_si_snr: float | None = None) -> tuple[int, int]:
    """(hits, total) over rows with a scorable label, optionally only streams with owner SI-SNR >= floor."""
    rs = [r for r in rows if r["method"] == method and r.get("label_ok") is not None
          and (min_si_snr is None or r["owner_si_snr"] >= min_si_snr)]
    return sum(bool(r["label_ok"]) for r in rs), len(rs)


METHODS = {
    "mixture": mixture_bound,
    "nmf_mfcc": blind_nmf.nmf_mfcc,
    "ceemdan_nmf_mfcc": blind_nmf.ceemdan_nmf_mfcc,
    "nmf_envelope_swap": blind_nmf.nmf_envelope_swap,
    "sepid_blind": blind_nmf.sepid_blind,
    "supervised_nmf": supervised_nmf,
    "sepformer3": sepformer3,
    "sepformer_bisect": sepformer_bisect,
    "sepformer_bisect_ft": sepformer_bisect_ft,
    "oracle_irm": oracle_bound,
}


def score(ests: np.ndarray, refs: np.ndarray, speakers: list[str]) -> list[dict]:
    """Per-speaker metrics after matching estimates to speakers by BSS Eval's best permutation."""
    ests = ests.copy()
    silent = ~np.any(ests, axis=1)
    if silent.any():  # an empty NMF group yields an all-zero source, which BSS Eval rejects
        ests[silent] = 1e-9 * np.random.default_rng(0).standard_normal((silent.sum(), ests.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # mir_eval.separation deprecated; pinned <0.9
        sdr, sir, sar, perm = mir_eval.separation.bss_eval_sources(refs, ests, compute_permutation=True)
    return [{"speaker": s, "est_index": int(perm[j]), "n_silent": int(silent.sum()),
             "est_silent": bool(silent[perm[j]]), "sdr": float(sdr[j]), "sir": float(sir[j]),
             "sar": float(sar[j]), "si_snr": si_snr(ests[perm[j]], refs[j])} for j, s in enumerate(speakers)]


def load_mixture(mix_id: str, speakers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    folder = PARTY_DIR / mix_id
    mix = sf.read(folder / "mix.wav", dtype="float64")[0]
    refs = np.stack([sf.read(folder / f"s_{s}.wav", dtype="float64")[0] for s in speakers])
    return mix, refs


def evaluate_one(args: tuple[str, list[str], bool]) -> tuple[list[dict], dict]:
    """Pool worker: run every method on one mixture. Returns rows and (optionally) matched estimates."""
    mix_id, speakers, keep = args
    mix, refs = load_mixture(mix_id, speakers)
    rows, kept = [], {}
    for name, fn in METHODS.items():
        ests = fn(mix, refs)
        scored = score(ests, refs, speakers)
        owner, quality = label_truth(ests, refs) if name in LABELED_METHODS else ([None] * len(ests),) * 2
        for j, r in enumerate(scored):  # row j of a labeled method = the stream ECAPA called speakers[j]
            r["label_ok"] = None if owner[j] is None else owner[j] == j
            r["owner_si_snr"] = quality[j]
        rows += [{"id": mix_id, "method": name, **r} for r in scored]
        if keep:
            kept[name] = np.stack([ests[r["est_index"]] for r in scored])
    return rows, kept


def export_listening(mix_id: str, speakers: list[str], matched: dict) -> None:
    mix, refs = load_mixture(mix_id, speakers)
    out = LISTEN_DIR / mix_id
    for name, sigs in {"reference": refs, **matched}.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        for s, x in zip(speakers, sigs):
            peak = np.abs(x).max()
            sf.write(out / name / f"{s}.wav", x * (LISTEN_PEAK / peak) if peak > 0 else x, SR_OUT, subtype="PCM_16")
    sf.write(out / "mix.wav", mix, SR_OUT, subtype="PCM_16")


def summarize(rows: list[dict], speakers: list[str]) -> list[str]:
    """Markdown lines: overall table and SDR improvement per speaker (vs the unprocessed mix)."""
    base = {(r["id"], r["speaker"]): r for r in rows if r["method"] == "mixture"}
    by = defaultdict(list)
    for r in rows:
        r = {**r, "sdri": r["sdr"] - base[(r["id"], r["speaker"])]["sdr"],
             "si_snri": r["si_snr"] - base[(r["id"], r["speaker"])]["si_snr"]}
        by[r["method"]].append(r)
    fmt = lambda v: f"{np.mean(v):6.2f} ± {np.std(v):4.2f}"  # noqa: E731
    lines = ["| method | SDR | SIR | SAR | SI-SNR | SDRi | SI-SNRi |", "|---|---|---|---|---|---|---|"]
    for m in METHODS:
        if m in by:
            g = by[m]
            lines.append(f"| {m} | " + " | ".join(fmt([r[k] for r in g]) for k in
                                                  ("sdr", "sir", "sar", "si_snr", "sdri", "si_snri")) + " |")
    lines += ["", "SDRi per speaker (dB, mean over mixtures):", "",
              "| method | " + " | ".join(speakers) + " |", "|---|" + "---|" * len(speakers)]
    for m in METHODS:
        if m in by and m != "mixture":
            lines.append(f"| {m} | " + " | ".join(
                f"{np.mean([r['sdri'] for r in by[m] if r['speaker'] == s]):5.2f}" for s in speakers) + " |")
    return lines


def paired_ci(rows: list[dict], a: str, b: str, metric: str = "sdr") -> tuple[float, float, float]:
    """Mean per-mixture difference a-b (averaged over speakers) with a 95% bootstrap CI over mixtures."""
    val = defaultdict(dict)
    for r in rows:
        val[r["id"]].setdefault(r["method"], []).append(r[metric])
    diffs = np.array([np.mean(v[a]) - np.mean(v[b]) for v in val.values() if a in v and b in v])
    if diffs.size == 0:
        return float("nan"), float("nan"), float("nan")
    boots = diffs[np.random.default_rng(SEED).integers(0, len(diffs), (N_BOOT, len(diffs)))].mean(1)
    lo, hi = np.percentile(boots, (2.5, 97.5))
    return float(diffs.mean()), float(lo), float(hi)


def require_ceemdan_cache(ids: list[str]) -> None:
    """A CEEMDAN cache miss inside a worker silently costs ~7 min per mixture: fail fast instead."""
    if not any("ceemdan" in m or m == "sepid_blind" for m in METHODS):
        return
    missing = [i for i in ids if not (ceemdan_pre.CACHE_DIR / f"{ceemdan_pre.cache_key(
        sf.read(PARTY_DIR / i / 'mix.wav', dtype='float64')[0])}.npz").exists()]
    if missing:
        raise SystemExit(f"CEEMDAN cache missing for {missing}: run `python ceemdan_pre.py {PARTY_DIR}` first")


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def main(listen_ids: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta_path = PARTY_DIR / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing, run make_mix_party.py first")
    meta = json.loads(meta_path.read_text())
    speakers, ids = meta["speakers"], [m["id"] for m in meta["mixtures"]]
    listen_ids = ids[:2] if listen_ids is None else listen_ids
    require_ceemdan_cache(ids)
    jobs = [(i, speakers, i in listen_ids) for i in ids]
    uses_torch = any(m in METHODS for m in LABELED_METHODS)
    if uses_torch:  # download once here: parallel workers writing the same model dir can corrupt it
        sepid2.separate.load_separator(2, False)
        sepid2.separate.load_separator(2, True)
        sepid2.separate.load_separator(3, False)
        sepid2.speakers.load_encoder()
    processes = min(PROCESSES, TORCH_PROCESSES) if uses_torch else PROCESSES
    if processes > 1:
        os.environ["OMP_NUM_THREADS"] = "1"  # one BLAS thread per worker, no oversubscription
        os.environ["MKL_NUM_THREADS"] = "1"
        with Pool(processes, initializer=_init_worker) as pool:
            results = pool.map(evaluate_one, jobs)
    else:
        results = [evaluate_one(j) for j in jobs]
    rows = [r for res, _ in results for r in res]
    for (mix_id, _, keep), (_, matched) in zip(jobs, results):
        if keep:
            export_listening(mix_id, speakers, matched)
    with RESULTS_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Option B: blind separation of all 4 speakers", "",
             f"{len(ids)} mixtures x {len(speakers)} speakers, equal loudness (each speaker at about -4.8 dB "
             "against the other three). Mean ± std over all speaker-mixture pairs.", ""]
    lines += summarize(rows, speakers)
    lines += ["", "Paired difference vs Baseline 1 (nmf_mfcc), SDR averaged over speakers, 95% bootstrap CI over mixtures:", ""]
    for m in METHODS:
        if m not in ("mixture", BASELINE):
            mean, lo, hi = paired_ci(rows, m, BASELINE)
            flag = " (CI excludes 0)" if lo > 0 or hi < 0 else ""
            lines.append(f"- {m}: {mean:+.2f} dB [{lo:+.2f}, {hi:+.2f}]{flag}")
    labeled = [m for m in LABELED_METHODS if m in METHODS]
    if labeled:
        lines += ["", f"Speaker selection accuracy (ECAPA, {ENROLL_S:.0f} s enrollment from other sessions; "
                  "label vs true owner by one-to-one SI-SNR matching; silent streams excluded; chance = 25%):", ""]
        for m in labeled:
            parts = []
            for name, floor in (("all streams", None), (f"streams with SI-SNR >= {SELECTION_MIN_SI_SNR:.0f} dB",
                                                        SELECTION_MIN_SI_SNR)):
                h, n = selection_accuracy(rows, m, floor)
                parts.append(f"{name} {h}/{n} = {h / n:.0%}" if n else f"{name}: none")
            lines.append(f"- {m}: " + "; ".join(parts))
    lines += ["", "Notes:",
              "- Estimates are matched to speakers by BSS Eval's best permutation (chosen to maximise SIR); "
              "blind methods get this matching for free, bounds do not need it.",
              "- The 12 mixtures reuse overlapping windows of the same 4 short test recordings, so they are "
              "correlated: the CI above is optimistic. Treat it as indicative, not as a significance test.",
              "- CEEMDAN methods separate the kurtosis-filtered signal, so dropped IMFs count as error in SDR/SAR.",
              "- L2 normalization (sepid_blind) only rescales; all metrics here are scale-invariant.",
              "- supervised_nmf uses 32 bases per speaker learned from each speaker's own training audio "
              f"(known speakers); blind methods learn {blind_nmf.N_COMPONENTS} components from the mixture alone.",
              "- n_silent in results.csv counts empty NMF groups (all-zero estimates), which score very low.",
              "- sepformer3 and sepformer_bisect run pretrained English (WSJ0-mix) models; sepformer_bisect_ft runs "
              "the same 2-speaker model fine-tuned on IndoMix (Indonesian Common Voice, read speech).",
              "- All sepformer* run at 8 kHz: everything above 4 kHz is lost and "
              "counts as error against the 16 kHz references. sepformer3 outputs 3 streams for 4 speakers, so one "
              "speaker per mixture always gets silence.",
              "- Selection uses forced one-to-one assignment (no rejection threshold), so it is an upper bound on a "
              "deployed system that rejects low-similarity streams. Counts are correlated across the 12 mixtures."]
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n".join(lines))
    log.info("\nresults: %s, %s; audio: %s", RESULTS_CSV, RESULTS_MD, LISTEN_DIR)


if __name__ == "__main__":
    main()
