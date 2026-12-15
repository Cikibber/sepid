"""IndoMix: speaker-disjoint multi-talker mixtures from Common Voice Indonesian (CC0, Mozilla Data Collective).

Speakers (client_id) are split 80/10/10 into train/valid/test per gender, so no test voice is ever
heard in training; valid/test clips whose sentence is also read in train are dropped, and no
mixture contains the same sentence twice. (A client_id is a browser profile, not a verified person.) Each mixture takes N distinct speakers, one random clip each, trims silence,
sets every source to a random active level in LEVEL_DB, truncates to the shortest ('min' mode,
as WSJ0-2mix), sums, and scales everything down if the peak exceeds PEAK_LIMIT.

Writes <out>/<sr>k/<n>spk/<split>/{mix,s1..sN}/<ID>.wav plus <split>.csv
(ID, duration, mix_wav, s1_wav..sN_wav, genders, speakers; wav paths relative to the CSV's folder,
so the dataset can be moved/uploaded) and split_speakers.json.

Run: python -m sepid2.indomix <cv_dir> <out_dir> [--n-src 2 3 4] [--train 20000 --valid 1000 --test 1000]
"""
import argparse
import csv
import json
import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from prepare_data import active_rms_db

SPLIT_FRACS = {"train": 0.8, "valid": 0.1, "test": 0.1}
LEVEL_DB = (-33.0, -25.0)
PEAK_LIMIT = 0.9
TRIM_TOP_DB = 30
MIN_CLIP_S = 1.5  # after trimming; shorter clips are skipped
GENDERS = {"male": "M", "male_masculine": "M", "female": "F", "female_feminine": "F"}
MAX_PLAN_TRIES = 50  # redraws allowed per mixture to avoid a repeated sentence

log = logging.getLogger("indomix")


def read_clips(tsv: Path) -> list[dict]:
    """Rows of a Common Voice TSV as {client_id, path, gender in M/F/U}."""
    with tsv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows or not {"client_id", "path"} <= set(rows[0]):
        raise SystemExit(f"{tsv}: expected a Common Voice TSV with client_id and path columns")
    return [{"client_id": r["client_id"], "path": r["path"],
             "gender": GENDERS.get((r.get("gender") or "").strip(), "U"),
             "sentence": (r.get("sentence_id") or r.get("sentence") or r["path"]).strip()}
            for r in rows]


def group_by_speaker(clips: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for c in clips:
        out.setdefault(c["client_id"], []).append(c)
    return out


def split_speakers(clips: list[dict], seed: int) -> dict[str, list[str]]:
    """Speaker-disjoint split, stratified by gender, deterministic for a given seed."""
    by_spk = group_by_speaker(clips)
    if len(by_spk) < len(SPLIT_FRACS):
        raise ValueError(f"need at least {len(SPLIT_FRACS)} speakers, got {len(by_spk)}")
    rng = np.random.default_rng(seed)
    split: dict[str, list[str]] = {k: [] for k in SPLIT_FRACS}
    for g in ("F", "M", "U"):
        ids = sorted(s for s, cs in by_spk.items() if cs[0]["gender"] == g)
        rng.shuffle(ids)
        n_valid = round(len(ids) * SPLIT_FRACS["valid"])
        n_test = round(len(ids) * SPLIT_FRACS["test"])
        split["valid"] += ids[:n_valid]
        split["test"] += ids[n_valid:n_valid + n_test]
        split["train"] += ids[n_valid + n_test:]
    if not all(split.values()):
        raise ValueError(f"a split ended up empty: { {k: len(v) for k, v in split.items()} }")
    return {k: sorted(v) for k, v in split.items()}


def split_clips(clips: list[dict], split: dict[str, list[str]]) -> dict[str, dict[str, list[dict]]]:
    """Per split: speaker -> clips. Valid/test clips whose sentence is read in train are dropped."""
    by_spk = group_by_speaker(clips)
    train_sentences = {c["sentence"] for s in split["train"] for c in by_spk.get(s, [])}
    pools: dict[str, dict[str, list[dict]]] = {}
    for name, speakers in split.items():
        pool = {}
        for s in speakers:
            keep = by_spk.get(s, []) if name == "train" else [c for c in by_spk.get(s, []) if c["sentence"] not in train_sentences]
            if keep:
                pool[s] = keep
        pools[name] = pool
    return pools


def plan_mixtures(by_spk: dict[str, list[dict]], n_src: int, n_mix: int, rng: np.random.Generator) -> list[list[dict]]:
    """n_mix lists of n_src clips: distinct speakers (uniform), one clip each (uniform), distinct sentences."""
    speakers = sorted(by_spk)
    if len(speakers) < n_src:
        raise ValueError(f"{n_src}-speaker mixtures need {n_src} speakers, split has {len(speakers)}")
    plans = []
    for _ in range(n_mix):
        for _ in range(MAX_PLAN_TRIES):
            chosen = rng.choice(len(speakers), size=n_src, replace=False)
            plan = [by_spk[speakers[i]][rng.integers(len(by_spk[speakers[i]]))] for i in chosen]
            if len({c.get("sentence", c["path"]) for c in plan}) == n_src:
                plans.append(plan)
                break
        else:
            raise ValueError(f"could not draw {n_src} clips with distinct sentences in {MAX_PLAN_TRIES} tries")
    return plans


def mix_sources(sources: list[np.ndarray], levels_db: list[float], sr: int = 16000) -> tuple[np.ndarray, list[np.ndarray]]:
    """Truncate to the shortest source, set each to its active level, sum, then peak-limit all together."""
    n = min(len(s) for s in sources)
    scaled = [s[:n] * 10 ** ((lvl - active_rms_db(s[:n], sr)) / 20) for s, lvl in zip(sources, levels_db)]
    mix = np.sum(scaled, axis=0)
    peak = np.abs(mix).max()
    if peak > PEAK_LIMIT:
        scaled = [s * (PEAK_LIMIT / peak) for s in scaled]
        mix = np.sum(scaled, axis=0)
    return mix, scaled


def load_clip(path: str, sr: int) -> np.ndarray | None:
    """Mono, resampled, silence-trimmed clip; None if it is too short or unreadable."""
    try:
        x, file_sr = sf.read(path, dtype="float32", always_2d=True)
    except (RuntimeError, sf.LibsndfileError) as e:
        log.warning("skip unreadable clip %s: %s", path, e)
        return None
    x = x.mean(axis=1)
    if file_sr != sr:
        g = np.gcd(file_sr, sr)
        x = resample_poly(x, sr // g, file_sr // g)
    x, _ = librosa.effects.trim(x, top_db=TRIM_TOP_DB)
    return x if len(x) >= MIN_CLIP_S * sr else None


def _write_split(plans: list[list[dict]], clips_dir: Path, out: Path, split: str, n_src: int, sr: int,
                 rng: np.random.Generator) -> int:
    folder = out / split
    for name in ["mix"] + [f"s{k}" for k in range(1, n_src + 1)]:
        (folder / name).mkdir(parents=True, exist_ok=True)
    rows = []
    for i, plan in enumerate(plans):
        sources = [load_clip(str(clips_dir / c["path"]), sr) for c in plan]
        if any(s is None for s in sources):
            continue
        try:
            mix, scaled = mix_sources(sources, list(rng.uniform(*LEVEL_DB, size=n_src)), sr)
        except ValueError as e:  # a clip with no speech-level frames (active_rms_db refuses it)
            log.warning("skip mixture %d: %s", i, e)
            continue
        mix_id = f"{split}_{n_src}spk_{i:06d}"
        row = {"ID": mix_id, "duration": round(len(mix) / sr, 4)}
        for key, sub, sig in [("mix_wav", "mix", mix)] + [(f"s{k}_wav", f"s{k}", x) for k, x in enumerate(scaled, 1)]:
            rel = Path(split) / sub / f"{mix_id}.wav"
            sf.write(out / rel, np.clip(sig, -1, 1), sr, subtype="PCM_16")
            row[key] = rel.as_posix()
        row["genders"] = "".join(c["gender"] for c in plan)
        row["speakers"] = " ".join(c["client_id"][:12] for c in plan)
        rows.append(row)
    if not rows:
        raise SystemExit(f"{split} {n_src}spk: no mixtures written (all clips unreadable or too short)")
    with (out / f"{split}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def build(cv_dir: Path, out_dir: Path, n_srcs: tuple[int, ...], sizes: dict[str, int], sr: int = 8000,
          seed: int = 2026, tsv_name: str = "validated.tsv") -> None:
    clips = read_clips(cv_dir / tsv_name)
    split = split_speakers(clips, seed)
    pools = split_clips(clips, split)
    root = out_dir / f"{sr // 1000}k"
    root.mkdir(parents=True, exist_ok=True)
    (root / "split_speakers.json").write_text(json.dumps(split, indent=1))
    rng = np.random.default_rng(seed)
    for n_src in n_srcs:
        for name, n_mix in sizes.items():
            pool = pools[name]
            n = _write_split(plan_mixtures(pool, n_src, n_mix, rng), cv_dir / "clips", root / f"{n_src}spk", name, n_src, sr, rng)
            log.info("%dspk %-5s %6d mixtures (%d speakers)", n_src, name, n, len(pool))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cv_dir", type=Path, help="extracted Common Voice Indonesian folder (validated.tsv, clips/)")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--n-src", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--valid", type=int, default=1000)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--sr", type=int, default=8000, help="8000 matches the pretrained SepFormer models")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tsv", default="validated.tsv", help="clip list inside cv_dir (use one whose audio is all present)")
    a = ap.parse_args()
    build(a.cv_dir, a.out_dir, tuple(a.n_src), {"train": a.train, "valid": a.valid, "test": a.test}, a.sr, a.seed,
          a.tsv)


if __name__ == "__main__":
    main()
