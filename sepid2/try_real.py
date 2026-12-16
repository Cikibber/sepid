"""Try SepID on a real phone recording: separate, label each stream by enrollment, save to listen.

Run: python -m sepid2.try_real mix.wav -n 4 --enroll Celi=data/Celi.wav --enroll Bentley=data/Bentley.wav
     [--out data/real_test/run1] [--pretrained]
Writes <out>/streamK_<name|unknown>.wav (16 kHz) and <out>/report.json (labels, cosine per profile, timing).
Without --enroll every stream stays unknown (separation only).
"""
import argparse
import json
import logging
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from sepid2.separate import SR_IN, SUPPORTED, separate
from sepid2.speakers import DEFAULT_THRESHOLD, MIN_MARGIN, assign, embed, runner_up

WAV_PEAK = 0.99  # PCM clips above 1.0
MAX_BOOST = 4.0  # +12 dB at most, so a nearly silent stream does not become loud noise
log = logging.getLogger("sepid2.try_real")


def load_mono16(path: Path) -> np.ndarray:
    """Any wav -> mono float64 at 16 kHz (channels averaged)."""
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR_IN:
        g = gcd(SR_IN, sr)
        x = resample_poly(x, SR_IN // g, sr // g)
    return x


def parse_enroll(items: list[str]) -> dict[str, str]:
    """['Celi=path.wav', ...] -> {'Celi': 'path.wav'} (split on the first '=')."""
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--enroll expects NAME=PATH, got {item!r}")
        out[name] = path
    return out


def playback_level(streams: np.ndarray) -> np.ndarray:
    """Copy of streams with quiet voices raised to the loudest one's RMS (at most MAX_BOOST, peaks under WAV_PEAK).

    For listening only: one gain per stream, so leakage inside a stream is raised with the voice.
    """
    peak = np.abs(streams).max(axis=1)
    headroom = np.divide(WAV_PEAK, peak, out=np.ones_like(peak), where=peak > 0)
    rms = np.sqrt((streams ** 2).mean(axis=1))
    target = (rms * np.minimum(1.0, headroom)).max()
    boost = np.minimum(MAX_BOOST, np.divide(target, rms, out=np.ones_like(rms), where=rms > 0))
    return streams * np.minimum(boost, headroom)[:, None]


def run(mix: np.ndarray, n_src: int, profiles: dict[str, np.ndarray], out_dir: Path, finetuned: bool = True,
        threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Separate mix, label streams against profiles, write wavs + report.json; returns the report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    streams = separate(mix, n_src, finetuned=finetuned)
    sep_s = time.perf_counter() - t0
    names = list(profiles)
    embs, usable = [], []
    for x in streams:
        try:
            embs.append(embed(x))
            usable.append(True)
        except ValueError:  # silent stream
            embs.append(None)
            usable.append(False)
    labels: list[str | None] = [None] * len(streams)
    if names and any(usable):
        idx = [i for i, ok in enumerate(usable) if ok]
        got = assign(np.stack([embs[i] for i in idx]), profiles, threshold)
        for i, lab in zip(idx, got):
            labels[i] = lab
    report = {"n_src": n_src, "finetuned": finetuned, "threshold": threshold,
              "min_margin": MIN_MARGIN, "duration_s": len(mix) / SR_IN,
              "separate_s": round(sep_s, 2), "streams": []}
    for k, (x, lab, e) in enumerate(zip(playback_level(streams), labels, embs), start=1):
        fname = f"stream{k}_{lab or 'unknown'}.wav"
        sf.write(out_dir / fname, x.astype(np.float32), SR_IN)
        cos = {} if e is None else {n: round(float(e @ profiles[n]), 3) for n in names}
        rival, margin = (None, None) if e is None else runner_up(e, profiles, lab)
        confident = None if lab is None or margin is None else bool(margin >= MIN_MARGIN)  # None = no rival to compare
        report["streams"].append({"file": fname, "label": lab, "cosine": cos, "confident": confident,
                                  "margin": None if margin is None else round(margin, 3), "runner_up": rival})
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mix", type=Path)
    ap.add_argument("-n", "--n-src", type=int, choices=SUPPORTED, required=True)
    ap.add_argument("--enroll", action="append", default=[], help="NAME=PATH, repeat per speaker")
    ap.add_argument("--out", type=Path, default=Path("data/real_test/run"))
    ap.add_argument("--pretrained", action="store_true", help="English pretrained models (baseline)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profiles = {name: embed(load_mono16(Path(p))) for name, p in parse_enroll(a.enroll).items()}
    report = run(load_mono16(a.mix), a.n_src, profiles, a.out, finetuned=not a.pretrained, threshold=a.threshold)
    for s in report["streams"]:
        doubt = f"  NOT SURE, close to {s['runner_up']}" if s["confident"] is False else ""
        log.info("%-24s label=%-10s cosine=%s%s", s["file"], s["label"], s["cosine"], doubt)
    log.info("separation %.1f s for %.1f s of audio -> %s", report["separate_s"], report["duration_s"], a.out)


if __name__ == "__main__":
    main()
