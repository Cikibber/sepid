"""Phase 1: build controlled test mixtures and train/test splits from data/clean_16k/.

Split per session: each speaker's highest-numbered audience session (else 'speaker') is held out whole as
test data; every other session is concatenated into data/train/<speaker>.wav (for NMF bases).
A speaker with a single recording falls back to a time split (first TRAIN_FRAC = train). Test mixtures = target segment + 3 interferer
segments, scaled to an exact SIR and peak-normalized so nothing clips.

Run: python make_mix.py   (after prepare_data.py)
"""
import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from prepare_data import OUT_DIR as CLEAN_DIR, SR_OUT, TARGET_SPEAKER, active_mask

TRAIN_DIR = Path("data/train")
MIX_DIR = Path("data/mixtures")
TRAIN_FRAC = 0.7
SPLIT_GAP_S = 1.0  # time-split fallback only: drop 1 s so no utterance straddles train and test
SEG_S = 5.0
SIR_LEVELS_DB = (-5.0, 0.0, 5.0)
DRAWS_PER_SEGMENT = 2  # different interferer offsets per target segment
PEAK_TARGET = 0.9
MIN_ACTIVE_FRAC = 0.5  # target and interferer windows must be at least half speech
MAX_DRAWS = 100
SEED = 2026

log = logging.getLogger("make_mix")


def power_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-20))


def mix_at_sir(target: np.ndarray, interferers: list[np.ndarray], sir_db: float
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale summed interferers to sir_db below the target, then peak-normalize all three.

    Returns (mix, target_ref, interference_ref) with mix == target_ref + interference_ref.
    """
    interference = np.sum(interferers, axis=0)
    gain = 10 ** ((power_db(target) - power_db(interference) - sir_db) / 20)
    tgt, itf = target.copy(), interference * gain
    scale = PEAK_TARGET / max(np.abs(tgt + itf).max(), 1e-12)
    tgt, itf = tgt * scale, itf * scale
    return tgt + itf, tgt, itf


def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Time split of one recording: first TRAIN_FRAC minus a gap is train, last 1-TRAIN_FRAC is test."""
    cut = int(len(x) * TRAIN_FRAC)
    gap = min(int(SPLIT_GAP_S * SR_OUT), cut // 10)
    return x[:cut - gap], x[cut:]


def pick_test_session(sessions: list[str]) -> str | None:
    """Highest-numbered audience session, else 'speaker', else None (single solo recording)."""
    aud = [s for s in sessions if re.fullmatch(r"aud\d+", s)]
    if aud:
        return max(aud, key=lambda s: int(s[3:]))
    if "speaker" in sessions:
        return "speaker"
    return None


def split_sessions(sessions: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Hold out one whole session as test; concatenate the rest as train. Returns (train, test, info)."""
    if len(sessions) == 1:
        name, x = next(iter(sessions.items()))
        log.warning("only one recording (%s): train and test come from the SAME recording", name)
        train, test = split(x)
        return train, test, {"train": [f"{name} (first {TRAIN_FRAC:.0%})"],
                             "test": f"{name} (last {1 - TRAIN_FRAC:.0%})", "same_recording": True}
    held_out = pick_test_session(list(sessions))
    if held_out is None:
        raise ValueError(f"no test session (audN or speaker) among {sorted(sessions)}")
    train_names = sorted(k for k in sessions if k != held_out)
    train = np.concatenate([sessions[k] for k in train_names])
    return train, sessions[held_out], {"train": train_names, "test": held_out, "same_recording": False}


def load_split(clean_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Read clean_dir/<speaker>/<session>.wav and split every speaker by session."""
    speakers = sorted(d for d in clean_dir.iterdir() if d.is_dir() and any(d.glob("*.wav"))) if clean_dir.is_dir() else []
    if not speakers:
        raise SystemExit(f"no <speaker>/<session>.wav files in {clean_dir}/, run prepare_data.py first")
    train, test, info = {}, {}, {}
    for d in speakers:
        sessions = {}
        for f in sorted(d.glob("*.wav")):
            x, sr = sf.read(f, dtype="float64")
            if sr != SR_OUT:
                raise SystemExit(f"{f}: expected {SR_OUT} Hz, got {sr}")
            sessions[f.stem] = x
        try:
            train[d.name], test[d.name], info[d.name] = split_sessions(sessions)
        except ValueError as e:
            raise SystemExit(f"{d.name}: {e}") from e
        log.info("%-8s train %6.1fs %s | test %5.1fs %s", d.name, len(train[d.name]) / SR_OUT,
                 info[d.name]["train"], len(test[d.name]) / SR_OUT, info[d.name]["test"])
    return train, test, info


def clear_mix_dirs(root: Path) -> None:
    """Remove old mixNNN/ dirs (generated) so a smaller rerun leaves no orphans; results files stay."""
    for d in root.glob("mix[0-9]*"):
        if d.is_dir():
            shutil.rmtree(d)


def draw_active_offset(x: np.ndarray, seg: int, rng: np.random.Generator) -> int:
    """Random window start whose content is mostly speech, so SIR scaling never amplifies a pause."""
    for _ in range(MAX_DRAWS):
        o = int(rng.integers(0, len(x) - seg + 1))
        if active_mask(x[o:o + seg]).mean() >= MIN_ACTIVE_FRAC:
            return o
    raise SystemExit(f"no window with >= {MIN_ACTIVE_FRAC:.0%} speech after {MAX_DRAWS} draws")


def write(path: Path, x: np.ndarray) -> None:
    sf.write(path, x, SR_OUT, subtype="FLOAT")  # float keeps refs exact for metric computation


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(SEED)
    seg = int(SEG_S * SR_OUT)
    train, test, split_info = load_split(CLEAN_DIR)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    MIX_DIR.mkdir(parents=True, exist_ok=True)
    for stale in TRAIN_DIR.glob("*.wav"):
        stale.unlink()  # generated output only; avoids bases for speakers that no longer exist
    for name, x in train.items():
        write(TRAIN_DIR / f"{name}.wav", x)
    clear_mix_dirs(MIX_DIR)

    if TARGET_SPEAKER not in test:
        raise SystemExit(f"target {TARGET_SPEAKER}.wav missing")
    interferer_names = [k for k in test if k != TARGET_SPEAKER]
    short = [k for k in interferer_names if len(test[k]) < seg]
    if short:
        raise SystemExit(f"test portion shorter than {SEG_S}s for {short}")

    target_full = test[TARGET_SPEAKER]
    if len(target_full) < seg:
        raise SystemExit(f"target test portion shorter than {SEG_S}s")
    meta = []
    for t_start in range(0, len(target_full) - seg + 1, seg):
        target = target_full[t_start:t_start + seg]
        active = float(active_mask(target).mean())
        if active < MIN_ACTIVE_FRAC:
            log.warning("skip target segment at %.1fs: only %.0f%% active", t_start / SR_OUT, active * 100)
            continue
        for _ in range(DRAWS_PER_SEGMENT):
            offsets = {k: draw_active_offset(test[k], seg, rng) for k in interferer_names}
            interferers = [test[k][o:o + seg] for k, o in offsets.items()]
            for sir in SIR_LEVELS_DB:
                mix_id = f"mix{len(meta):03d}"
                out = MIX_DIR / mix_id
                out.mkdir(exist_ok=True)
                mix, tgt, itf = mix_at_sir(target, interferers, sir)
                write(out / "mix.wav", mix)
                write(out / "target.wav", tgt)
                write(out / "interference.wav", itf)
                meta.append({
                    "id": mix_id, "sir_db": sir, "target": TARGET_SPEAKER,
                    "target_start_s": round(t_start / SR_OUT, 3), "target_active_frac": round(active, 2),
                    "interferer_start_s": {k: round(o / SR_OUT, 3) for k, o in offsets.items()},
                    "measured_sir_db": round(power_db(tgt) - power_db(itf), 3),
                })
    if not meta:
        raise SystemExit("no mixtures produced: every target segment was mostly silence")
    (MIX_DIR / "meta.json").write_text(json.dumps(
        {"sr": SR_OUT, "seg_s": SEG_S, "split": split_info, "seed": SEED, "mixtures": meta}, indent=2))
    log.info("wrote %d mixtures to %s/", len(meta), MIX_DIR)


if __name__ == "__main__":
    main()
