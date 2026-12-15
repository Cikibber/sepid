"""Team benchmark: balanced 2/3/4-speaker mixtures from our own solo recordings (test only, never training).

Reads a private people.json that maps anonymous codes to recordings, and writes the same layout as
sepid2.benchmark, so `benchmark eval <out> team` scores it. Only the codes leave this module.

people.json: {"P1": {"gender": "M", "enroll": {"path": ..., "text": ...}, "takes": [{"path": ..., "text": ...}, ...]}}
`text` names the script that was read: one mixture never holds the same text twice.

Run: python -m sepid2.team_mix data/real/people.json data/real/team_bench
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from make_mix import MIN_ACTIVE_FRAC, SEG_S
from prepare_data import active_mask
from sepid2.benchmark import PER_COMBO, SR, plan_balanced
from sepid2.indomix import _write_split
from sepid2.try_real import load_mono16

SPLIT = "team"
SEED = 2028
ENROLL_S = 30  # the app asks for about 30 s

log = logging.getLogger("team_mix")


def speech_windows(x: np.ndarray) -> list[np.ndarray]:
    """Consecutive SEG_S windows that are mostly speech; the short tail is dropped."""
    n = int(SEG_S * SR)
    level = active_mask(x, SR)  # judged on the whole take, so a quiet pause is not mistaken for speech
    per = len(x) // len(level)
    return [x[i:i + n] for i in range(0, len(x) - n + 1, n)
            if level[i // per:(i + n) // per].mean() >= MIN_ACTIVE_FRAC]


def build(people_json: Path, out: Path, per_combo: dict[int, int] = PER_COMBO) -> None:
    people = json.loads(people_json.read_text(encoding="utf-8"))
    for code, p in people.items():
        if p["gender"] not in ("F", "M"):
            raise SystemExit(f"{code}: gender must be F or M, got {p['gender']!r}")
        own = p["enroll"]
        if any(Path(t["path"]).resolve() == Path(own["path"]).resolve() or t["text"] == own["text"] for t in p["takes"]):
            raise SystemExit(f"{code}: the enrollment recording (or its text) is also used in mixtures")
    (out / SPLIT / "enroll").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as tmp:
        pool = {}
        for code, p in people.items():
            sf.write(out / SPLIT / "enroll" / f"{code}.wav", load_mono16(Path(p["enroll"]["path"]))[:ENROLL_S * SR], SR)
            windows = [(t["text"], w) for t in p["takes"] for w in speech_windows(load_mono16(Path(t["path"])))]
            pool[code] = []
            for k, (text, w) in enumerate(windows):
                sf.write(Path(tmp) / f"{code}_{k}.wav", w, SR, subtype="FLOAT")
                pool[code].append({"client_id": code, "path": f"{code}_{k}.wav", "gender": p["gender"], "sentence": text})
            if not pool[code]:
                raise SystemExit(f"{code}: no {SEG_S:.0f} s window with enough speech")
            log.info("%s (%s): %d windows", code, p["gender"], len(windows))
        for n_src, count in per_combo.items():
            n = _write_split(plan_balanced(pool, n_src, count, rng), Path(tmp), out / f"{n_src}spk", SPLIT, n_src, SR, rng)
            log.info("%dspk: %d mixtures", n_src, n)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("people", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    build(a.people, a.out)


if __name__ == "__main__":
    main()
