"""Option B data: 4-speaker 'cocktail party' mixtures, every speaker is a target.

Each mixture takes one random speech-active 5 s window from the held-out TEST session of every
speaker, scales all four to the same power (so each faces the other three at about -4.8 dB), sums
them, and peak-normalizes. Every scaled source is saved, so every speaker can be scored.

Writes data/party/mixNNN/{mix.wav, s_<speaker>.wav} and data/party/meta.json.
Run: python make_mix_party.py   (after prepare_data.py)
"""
import json
import logging
from pathlib import Path

import numpy as np

from make_mix import CLEAN_DIR, PEAK_TARGET, SEG_S, clear_mix_dirs, draw_active_offset, load_split, write
from prepare_data import SR_OUT

PARTY_DIR = Path("data/party")
N_MIX = 12
SEED = 2027  # differs from make_mix.SEED so windows are drawn independently

log = logging.getLogger("make_mix_party")


def mix_equal(sources: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Scale every source to the same power, sum, and peak-normalize all by one common factor."""
    unit = [s / np.sqrt(np.mean(s ** 2) + 1e-20) for s in sources]
    mix = np.sum(unit, axis=0)
    scale = PEAK_TARGET / max(np.abs(mix).max(), 1e-12)
    return mix * scale, [u * scale for u in unit]


def load_test_portions() -> dict[str, np.ndarray]:
    """Held-out test session of every speaker (see make_mix.load_split)."""
    return load_split(CLEAN_DIR)[1]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test = load_test_portions()
    seg = int(SEG_S * SR_OUT)
    short = [k for k, v in test.items() if len(v) < seg]
    if short:
        raise SystemExit(f"test portion shorter than {SEG_S}s for {short}")
    rng = np.random.default_rng(SEED)
    speakers = list(test)
    clear_mix_dirs(PARTY_DIR)
    meta = []
    for i in range(N_MIX):
        offsets = {k: draw_active_offset(test[k], seg, rng) for k in speakers}
        mix, scaled = mix_equal([test[k][o:o + seg] for k, o in offsets.items()])
        out = PARTY_DIR / f"mix{i:03d}"
        out.mkdir(parents=True, exist_ok=True)
        write(out / "mix.wav", mix)
        for name, s in zip(speakers, scaled):
            write(out / f"s_{name}.wav", s)
        meta.append({"id": out.name, "start_s": {k: round(o / SR_OUT, 3) for k, o in offsets.items()}})
    (PARTY_DIR / "meta.json").write_text(json.dumps(
        {"sr": SR_OUT, "seg_s": SEG_S, "seed": SEED, "speakers": speakers, "mixtures": meta}, indent=2))
    log.info("wrote %d party mixtures (%s) to %s/", len(meta), ", ".join(speakers), PARTY_DIR)


if __name__ == "__main__":
    main()
