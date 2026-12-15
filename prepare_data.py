"""Phase 0: standardize raw recordings to mono 16 kHz, high-passed, level-matched.

Reads data/*.wav (never modified). File names map to (speaker, session):
  "<name>.wav" -> solo, "<name> speaker.wav" -> speaker, "<name> audiens sesi N.wav" -> audN.
Writes data/clean_16k/<speaker>/<session>.wav plus report.json.
Run: python prepare_data.py
"""
import json
import logging
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

RAW_DIR = Path("data")
OUT_DIR = RAW_DIR / "clean_16k"
SR_OUT = 16000
N_FFT = 1024  # 64 ms STFT window at 16 kHz, shared by every phase
HOP = 256
HPF_HZ = 80.0  # removes 50 Hz mains hum (seen in Celi.wav) and handling rumble
HPF_ORDER = 4
TARGET_ACTIVE_DB = -26.0  # active-speech level, ITU-T P.56 style convention
FRAME_S = 0.02
ACTIVE_RANGE_DB = 15.0  # frames within 15 dB of the loud frames count as speech
ACTIVE_FLOOR_DBFS = -60.0  # ...and must also be above this absolute level
TRIM_TOP_DB = 40
PEAK_LIMIT = 0.99
TARGET_SPEAKER = "Celi"  # female target; the other three are male interferers
F0_MIN, F0_MAX = 60.0, 400.0
# raw spellings -> one ID per person (unknown names pass through unchanged)
SPEAKER_ALIASES = {"bentley": "Bentley", "celi": "Celi", "ceeley": "Celi",
                   "wesli": "Wesley", "wesley": "Wesley", "william": "William"}
NAME_PATTERN = re.compile(r"^(?P<name>\S+?)(?:\s+(?P<speaker>speaker)|\s+audiens\s+sesi\s+(?P<n>\d+))?$",
                          re.IGNORECASE)

log = logging.getLogger("prepare_data")


def to_mono_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Average channels and resample to SR_OUT."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    if sr == SR_OUT:
        return mono.astype(np.float64)
    g = np.gcd(sr, SR_OUT)
    return resample_poly(mono, SR_OUT // g, sr // g)


def highpass(x: np.ndarray, sr: int = SR_OUT, cutoff: float = HPF_HZ) -> np.ndarray:
    """Zero-phase Butterworth high-pass."""
    sos = butter(HPF_ORDER, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def frame_db(x: np.ndarray, sr: int = SR_OUT) -> np.ndarray:
    n = int(FRAME_S * sr)
    k = len(x) // n
    rms = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-12)


def active_mask(x: np.ndarray, sr: int = SR_OUT) -> np.ndarray:
    """Speech frames: near the loud frames AND above an absolute floor (so digital silence is never 'active')."""
    db = frame_db(x, sr)
    return (db > np.percentile(db, 95) - ACTIVE_RANGE_DB) & (db > ACTIVE_FLOOR_DBFS)


def active_rms_db(x: np.ndarray, sr: int = SR_OUT) -> float:
    """RMS level (dBFS) over speech-active frames only."""
    db = frame_db(x, sr)
    active = db[active_mask(x, sr)]
    if active.size == 0:
        raise ValueError(f"no frames above {ACTIVE_FLOOR_DBFS} dBFS: recording is silent or far too quiet")
    return float(10 * np.log10(np.mean(10 ** (active / 10))))


def normalize_active_level(x: np.ndarray, target_db: float = TARGET_ACTIVE_DB) -> np.ndarray:
    return x * 10 ** ((target_db - active_rms_db(x)) / 20)


def estimate_snr_db(x: np.ndarray) -> float:
    """Loud-frame level minus noise-floor level (10th percentile frame)."""
    db = frame_db(x)
    return float(np.percentile(db, 95) - np.percentile(db, 10))


def median_f0(x: np.ndarray) -> float:
    f0, voiced, _ = librosa.pyin(x, fmin=F0_MIN, fmax=F0_MAX, sr=SR_OUT)
    return float(np.nanmedian(f0[voiced])) if voiced.any() else float("nan")


def parse_recording_name(stem: str) -> tuple[str, str]:
    """'Ceeley audiens sesi 3' -> ('Celi', 'aud3'); 'Wesley speaker' -> ('Wesley', 'speaker')."""
    m = NAME_PATTERN.match(stem.strip())
    if not m:
        raise SystemExit(f"cannot parse recording name {stem!r}: expected '<name>', "
                         "'<name> speaker' or '<name> audiens sesi <N>'")
    speaker = SPEAKER_ALIASES.get(m["name"].lower())
    if speaker is None:
        speaker = m["name"]
        log.warning("%r: speaker %r not in SPEAKER_ALIASES, treated as a new speaker", stem, speaker)
    session = f"aud{int(m['n'])}" if m["n"] else "speaker" if m["speaker"] else "solo"
    return speaker, session


def map_recordings(files: list[Path]) -> dict[Path, tuple[str, str]]:
    """Parse every file name; refuse two raw files that would write the same speaker/session."""
    mapping: dict[Path, tuple[str, str]] = {}
    seen: dict[tuple[str, str], Path] = {}
    for f in files:
        key = parse_recording_name(f.stem)
        if key in seen:
            raise SystemExit(f"{f.name} and {seen[key].name} both map to {key[0]}/{key[1]}; rename one")
        seen[key] = f
        mapping[f] = key
    return mapping


def process_file(path: Path, speaker: str, session: str) -> dict:
    raw, sr = sf.read(path, dtype="float64", always_2d=True)
    y = highpass(to_mono_16k(raw, sr))
    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)
    y = normalize_active_level(y)
    peak = float(np.abs(y).max())
    if peak > PEAK_LIMIT:
        log.warning("%s: peak %.2f after level match, scaling down to avoid clipping", path.name, peak)
        y *= PEAK_LIMIT / peak
    out = OUT_DIR / speaker / f"{session}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, y, SR_OUT, subtype="PCM_16")
    return {
        "file": path.name,
        "speaker": speaker,
        "session": session,
        "raw_sr": sr,
        "raw_channels": raw.shape[1],
        "duration_s": round(len(y) / SR_OUT, 2),
        "active_level_dbfs": round(active_rms_db(y), 2),
        "peak_dbfs": round(20 * np.log10(np.abs(y).max()), 2),
        "est_snr_db": round(estimate_snr_db(y), 1),
        "median_f0_hz": round(median_f0(y), 1),
    }


def check_target_pitch(rows: list[dict]) -> bool:
    """The female target's lowest session F0 should beat every male interferer's highest."""
    f0: dict[str, list[float]] = {}
    for r in rows:
        f0.setdefault(r["speaker"], []).append(r["median_f0_hz"])
    if TARGET_SPEAKER not in f0:
        log.error("target %s not found", TARGET_SPEAKER)
        return False
    if any(np.isnan(v) for vals in f0.values() for v in vals):
        log.error("a recording has no voiced frames (F0 is NaN); pitch check cannot pass")
        return False
    others = [max(v) for k, v in f0.items() if k != TARGET_SPEAKER]
    return all(min(f0[TARGET_SPEAKER]) > v for v in others)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = sorted(RAW_DIR.glob("*.wav"))
    if not files:
        raise SystemExit(f"no WAV files in {RAW_DIR}/")
    mapping = map_recordings(files)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUT_DIR.glob("*/*.wav"):
        stale.unlink()  # generated output only; a renamed raw file must not leave a phantom session
    rows = [process_file(p, *mapping[p]) for p in files]
    for r in rows:
        log.info("%-8s %-8s %5.1fs  level %6.1f dBFS  peak %6.1f dBFS  SNR %4.1f dB  F0 %5.1f Hz",
                 r["speaker"], r["session"], r["duration_s"], r["active_level_dbfs"], r["peak_dbfs"],
                 r["est_snr_db"], r["median_f0_hz"])
    pitch_ok = check_target_pitch(rows)
    log.info("target pitch check (%s highest F0): %s", TARGET_SPEAKER, "PASS" if pitch_ok else "FAIL")
    (OUT_DIR / "report.json").write_text(json.dumps({"files": rows, "target_pitch_ok": pitch_ok}, indent=2))


if __name__ == "__main__":
    main()
