"""Gender-balanced IndoMix benchmark: the same number of mixtures for every voice combination (FF, FM, MM, FFF, ...).

Why: IndoMix draws speakers at random, so its test set holds only 4 labelled women and very few
women-only mixtures. Here speakers without a gender label join by pitch (clearly high = F, clearly low = M,
in between = left out), and every combination gets the same number of mixtures.

Speakers keep their IndoMix split (seed 2026), so nobody in valid/test was heard in fine-tuning.
Choose models and thresholds on VALID only; run TEST once for the model that was chosen.
Mixtures are 16 kHz. Scores are computed at 8 kHz, so 8 kHz and 16 kHz models stay comparable.

Run: python -m sepid2.benchmark build data/external/cv22_id data/external/bench
     python -m sepid2.benchmark eval data/external/bench valid --name ft2b_ft3 [--pretrained] [--n-src 2 3 4]
     python -m sepid2.benchmark report valid --baseline pretrained
"""
import argparse
import csv
import logging
import os
import zlib
from collections import Counter, defaultdict
from functools import lru_cache, partial
from itertools import combinations_with_replacement
from multiprocessing import Pool, get_context
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from sepid2.indomix import (MAX_PLAN_TRIES, _write_split, load_clip, read_clips, split_clips,
                            split_speakers)
from sepid2.separate import finetuned_ckpt_path, separate
from sepid2.speakers import assign, embed, runner_up

SR = 16000
SR_SCORE = 8000
SPLIT_SEED = 2026  # the seed of the IndoMix sets used in fine-tuning: keeps test voices unseen
HIGH_F0, LOW_F0 = 190.0, 150.0  # Hz; agree with 90% of the labelled women and 84% of the labelled men
F0_CLIPS, F0_SECONDS, MIN_VOICED = 5, 6, 30
ENROLL_S = 10.0
PER_COMBO = {2: 60, 3: 50, 4: 40}
SILENT_SI_SNR = -30.0  # dB for an all-zero stream (the plain formula would give it a flattering 0 dB)
SILENT_MARGIN = -1.0
N_DISTRACTORS = 4  # extra enrolled people who are not in the mixture, as in the app's profile list
RESULTS_DIR = Path("data/bench")
N_BOOT = 2000

log = logging.getLogger("benchmark")


def voice_class(label: str, f0: float | None) -> str | None:
    """'F' / 'M' / None (left out). The label wins unless the pitch clearly contradicts it."""
    pitch = None if f0 is None else "F" if f0 >= HIGH_F0 else "M" if f0 < LOW_F0 else None
    if label == "U":
        return pitch
    return label if pitch in (None, label) else None


def _speaker_f0(paths: list[str]) -> float | None:
    """Median pitch over the clips; None when there is too little voiced speech."""
    voiced_f0: list[float] = []
    for p in paths:
        x = load_clip(p, SR)
        if x is not None:
            f0, voiced, _ = librosa.pyin(x[:SR * F0_SECONDS], fmin=65, fmax=400, sr=SR, frame_length=1024)
            voiced_f0 += list(f0[voiced])
    return float(np.median(voiced_f0)) if len(voiced_f0) >= MIN_VOICED else None


def classify_pool(pool: dict[str, list[dict]], clips_dir: Path, processes: int) -> dict[str, list[dict]]:
    """The pool with every clip's gender replaced by its speaker's voice class; unclear speakers dropped."""
    speakers = sorted(pool)
    jobs = [[str(clips_dir / c["path"]) for c in pool[s][:F0_CLIPS]] for s in speakers]
    with get_context("spawn").Pool(processes) as p:  # fork after importing torch hung on Kaggle (Linux)
        f0s = p.map(_speaker_f0, jobs, chunksize=2)
    classes = {s: voice_class(pool[s][0]["gender"], f0) for s, f0 in zip(speakers, f0s)}
    return {s: [{**c, "gender": classes[s]} for c in pool[s]] for s in speakers if classes[s]}


def reserve_enrollment(pool: dict[str, list[dict]],
                       rng: np.random.Generator) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """(enrollment clips, mixture clips) per speaker, disjoint. Speakers with a single clip are dropped."""
    enroll, mix = {}, {}
    for s, clips in sorted(pool.items()):
        if len(clips) < 2:
            continue
        order = [clips[i] for i in rng.permutation(len(clips))]
        n = min(3, len(order) // 2)
        enroll[s], mix[s] = order[:n], order[n:]
    return enroll, mix


def combos(n_src: int) -> list[str]:
    return ["".join(c) for c in combinations_with_replacement("FM", n_src)]


def plan_balanced(pool: dict[str, list[dict]], n_src: int, per_combo: int, rng: np.random.Generator) -> list[list[dict]]:
    """per_combo mixtures for every voice combination; distinct speakers and sentences inside each mixture."""
    by_class = {g: sorted(s for s, cs in pool.items() if cs[0]["gender"] == g) for g in "FM"}
    plans = []
    for combo in combos(n_src):
        need = {g: combo.count(g) for g in "FM"}
        if any(len(by_class[g]) < k for g, k in need.items()):
            log.warning("%s skipped: not enough speakers %s", combo, {g: len(v) for g, v in by_class.items()})
            continue
        done = 0
        for _ in range(per_combo * MAX_PLAN_TRIES):
            chosen = [s for g, k in need.items() for s in rng.choice(by_class[g], size=k, replace=False)]
            plan = [pool[s][rng.integers(len(pool[s]))] for s in chosen]
            if len({c["sentence"] for c in plan}) == n_src:
                plans.append(plan)
                done += 1
                if done == per_combo:
                    break
        else:
            raise ValueError(f"{combo}: could not draw {per_combo} mixtures with distinct sentences")
    return plans


def build(cv_dir: Path, out: Path, tsv: str = "available.tsv", processes: int = 8) -> None:
    clips = read_clips(cv_dir / tsv)
    pools = split_clips(clips, split_speakers(clips, SPLIT_SEED))
    for split in ("valid", "test"):
        rng = np.random.default_rng(SPLIT_SEED + (split == "test"))
        pool = classify_pool(pools[split], cv_dir / "clips", processes)
        enroll, mix_pool = reserve_enrollment(pool, rng)
        usable = {}
        (out / split / "enroll").mkdir(parents=True, exist_ok=True)
        for s, cs in enroll.items():
            parts = [x for x in (load_clip(str(cv_dir / "clips" / c["path"]), SR) for c in cs) if x is not None]
            if parts:
                sf.write(out / split / "enroll" / f"{s[:12]}.wav", np.concatenate(parts)[:int(ENROLL_S * SR)], SR)
                usable[s] = mix_pool[s]
        counts = {g: sum(cs[0]["gender"] == g for cs in usable.values()) for g in "FM"}
        log.info("%s: speakers %s", split, counts)
        for n_src, per_combo in PER_COMBO.items():
            n = _write_split(plan_balanced(usable, n_src, per_combo, rng), cv_dir / "clips", out / f"{n_src}spk",
                             split, n_src, SR, rng)
            with (out / f"{n_src}spk" / f"{split}.csv").open(encoding="utf-8", newline="") as fh:
                per = Counter("".join(sorted(row["genders"])) for row in csv.DictReader(fh))
            log.info("%s %dspk: %d mixtures %s (clips that are too short are skipped)", split, n_src, n, dict(per))


def build_train(cv_dir: Path, out: Path, n_src: int, sizes: dict[str, int], tsv: str = "available.tsv",
                processes: int = 4) -> None:
    """8 kHz train/valid mixtures for fine-tuning, equal counts per voice combination. The test split is not touched.

    Speakers are drawn uniformly, so the two women who own most of the female clips do not dominate.
    """
    clips = read_clips(cv_dir / tsv)
    pools = split_clips(clips, split_speakers(clips, SPLIT_SEED))
    for split, size in sizes.items():
        rng = np.random.default_rng(SPLIT_SEED + n_src)
        pool = classify_pool(pools[split], cv_dir / "clips", processes)
        plans = plan_balanced(pool, n_src, size // len(combos(n_src)), rng)
        missing = set(combos(n_src)) - {"".join(sorted(c["gender"] for c in p)) for p in plans}
        if missing:
            raise SystemExit(f"{split}: not enough speakers for {sorted(missing)}")
        rng.shuffle(plans)
        n = _write_split(plans, cv_dir / "clips", out / f"{n_src}spk", split, n_src, SR_SCORE, rng)
        log.info("%s %dspk: %d mixtures, speakers %s", split, n_src, n,
                 {g: sum(cs[0]["gender"] == g for cs in pool.values()) for g in "FM"})


def score(ests: np.ndarray, refs: np.ndarray, mix: np.ndarray) -> tuple[float, list[int]]:
    """(mean SI-SNR gain over the mix with the best stream order, owner[i] = reference matched to stream i)."""
    from evaluate import si_snr  # lazy: it needs mir_eval, which the Kaggle training run does not have

    quality = np.array([[si_snr(e, r) if e.any() else SILENT_SI_SNR for r in refs] for e in ests])
    i, j = linear_sum_assignment(-quality)
    return float(quality[i, j].mean() - np.mean([si_snr(mix, r) for r in refs])), [int(k) for k in j]


@lru_cache(maxsize=None)
def _profile(path: Path) -> np.ndarray:
    return embed(sf.read(path)[0])


def judge_labels(ests: np.ndarray, owner: list[int], names: list[str],
                 profiles: dict[str, np.ndarray]) -> tuple[list[bool], list[float]]:
    """(label correct?, margin) per stream; a silent stream counts as a wrong label with the lowest margin."""
    ok, margins = [False] * len(ests), [SILENT_MARGIN] * len(ests)
    embs = {}
    for k, x in enumerate(ests):
        try:
            embs[k] = embed(x)
        except ValueError:
            log.warning("silent stream: counted as a wrong label")
    if embs:
        for (k, e), lab in zip(embs.items(), assign(np.stack(list(embs.values())), profiles, threshold=-1.0)):
            ok[k] = lab == names[owner[k]]
            margins[k] = round(runner_up(e, profiles, lab)[1], 4)
    return ok, margins


def _evaluate_row(row: dict, folder: Path, enroll_dir: Path, method: str, finetuned: bool,
                  bisect: bool = False) -> dict:
    n_src = len(row["genders"])
    mix = sf.read(folder / row["mix_wav"])[0]
    refs = np.stack([sf.read(folder / row[f"s{k}_wav"])[0] for k in range(1, n_src + 1)])
    ests = separate(mix, n_src, finetuned=finetuned, bisect=bisect)
    gain, owner = score(*(resample_poly(x, SR_SCORE, SR, axis=-1) for x in (ests, refs, mix)))
    names = row["speakers"].split()
    absent = sorted({p.stem for p in enroll_dir.glob("*.wav")} - set(names))
    rng = np.random.default_rng(zlib.crc32(row["ID"].encode()))  # same distractors for every method
    extra = [str(s) for s in rng.choice(absent, size=min(N_DISTRACTORS, len(absent)), replace=False)]
    ok, margins = judge_labels(ests, owner, names, {s: _profile(enroll_dir / f"{s}.wav") for s in names + extra})
    return {"id": row["ID"], "n_src": n_src, "combo": "".join(sorted(row["genders"])),
            "speakers": " ".join(sorted(names)), "method": method,
            "weights": finetuned_ckpt_path(2 if n_src == 4 and bisect else n_src).name if finetuned else "pretrained",
            "si_snri": round(gain, 3), "labels_ok": " ".join(str(int(x)) for x in ok),
            "margins": " ".join(map(str, margins))}


def evaluate_split(root: Path, split: str, n_srcs: list[int], method: str, finetuned: bool, processes: int,
                   bisect: bool = False) -> None:
    """One results file per speaker count, so re-running one count keeps the others."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    threads = max(1, ((os.cpu_count() or 4) - 4) // processes)
    with Pool(processes, initializer=torch.set_num_threads, initargs=(threads,)) as pool:
        for n_src in n_srcs:
            folder = root / f"{n_src}spk"
            with (folder / f"{split}.csv").open(encoding="utf-8", newline="") as fh:
                todo = list(csv.DictReader(fh))
            job = partial(_evaluate_row, folder=folder, enroll_dir=root / split / "enroll", method=method,
                          finetuned=finetuned, bisect=bisect)
            rows = []
            for r in pool.imap(job, todo):
                rows.append(r)
                if len(rows) % 20 == 0:
                    log.info("%s %s %dspk %d/%d", split, method, n_src, len(rows), len(todo))
            out = RESULTS_DIR / f"{split}_{n_src}spk_{method}.csv"
            with out.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            log.info("-> %s", out)


def _bootstrap(values: list[float], groups: list[str]) -> tuple[float, float, float]:
    """Mean and 95% CI, resampling whole groups (the same people in one mixture = one group)."""
    by = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    cells = [np.array(v) for v in by.values()]
    rng = np.random.default_rng(0)
    means = [np.concatenate([cells[i] for i in rng.integers(len(cells), size=len(cells))]).mean() for _ in range(N_BOOT)]
    return float(np.mean(values)), *(float(x) for x in np.percentile(means, [2.5, 97.5]))


def summarize(rows: list[dict], baseline: str) -> list[str]:
    """Markdown table: SI-SNRi per combination and method, and each method's paired difference to the baseline."""
    methods = [baseline] + sorted({r["method"] for r in rows} - {baseline})
    cells = defaultdict(dict)
    for r in rows:
        cells[(int(r["n_src"]), r["combo"], r["method"])][r["id"]] = r
    lines = ["| n | combo | mixtures | speakers | " + " | ".join(methods)
             + " | " + " | ".join(f"{m} - {baseline} (95% CI)" for m in methods[1:]) + " |",
             "|" + "---|" * (3 + 2 * len(methods))]
    for n, combo in sorted({(k[0], k[1]) for k in cells}):
        base = cells.get((n, combo, baseline), {})
        groups_of = {i: r["speakers"] for m in methods for i, r in cells.get((n, combo, m), {}).items()}
        people = {s for g in groups_of.values() for s in g.split()}
        means, diffs = [], []
        for m in methods:
            own = cells.get((n, combo, m), {})
            means.append(f"{np.mean([float(r['si_snri']) for r in own.values()]):.2f}" if own else "n/a")
            shared = sorted(set(own) & set(base))
            if m != baseline:
                d = [float(own[i]["si_snri"]) - float(base[i]["si_snri"]) for i in shared]
                groups = [groups_of[i] for i in shared]
                diffs.append("n/a" if not d else f"{np.mean(d):+.2f} (one group, no CI)" if len(set(groups)) == 1
                             else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*_bootstrap(d, groups)))
        lines.append(f"| {n} | {combo} | {len(groups_of)} | {len(people)} | " + " | ".join(means + diffs) + " |")
    return lines


def confidence_table(rows: list[dict]) -> list[str]:
    """How often labels are right overall, and how well a margin cut-off catches the wrong ones."""
    ok = np.array([int(v) for r in rows for v in r["labels_ok"].split()], dtype=bool)
    margin = np.array([float(v) for r in rows for v in r["margins"].split()])
    lines = [f"labels: {len(ok)}, correct {ok.mean():.1%}", "",
             "| margin cut-off | flagged | wrong labels caught | correct when not flagged |", "|---|---|---|---|"]
    for cut in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3):
        flag = margin < cut
        caught = flag[~ok].mean() if (~ok).any() else float("nan")
        kept = ok[~flag].mean() if (~flag).any() else float("nan")
        lines.append(f"| {cut:.2f} | {flag.mean():.1%} | {caught:.1%} | {kept:.1%} |")
    return lines


def report(split: str, baseline: str) -> Path:
    rows = []
    for p in sorted(RESULTS_DIR.glob(f"{split}_*.csv")):
        with p.open(encoding="utf-8", newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not any(r["method"] == baseline for r in rows):
        raise SystemExit(f"no {split} results for baseline {baseline!r} in {RESULTS_DIR}")
    lines = [f"# Balanced {'team recordings' if split == 'team' else 'IndoMix'} benchmark: {split}", "",
             "SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus "
             f"{N_DISTRACTORS} others. CI: bootstrap over groups of speakers. Speakers are reused "
             "across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.", "",
             *summarize(rows, baseline)]
    for m in sorted({r["method"] for r in rows}):
        lines += ["", f"## Label confidence: {m}", "", *confidence_table([r for r in rows if r["method"] == m])]
    out = RESULTS_DIR / f"{split}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("cv_dir", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--processes", type=int, default=8)
    t = sub.add_parser("build-train", help="balanced 8 kHz train/valid sets for sepid2.finetune")
    t.add_argument("cv_dir", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--n-src", type=int, required=True, choices=(2, 3, 4))
    t.add_argument("--train", type=int, default=20000)
    t.add_argument("--valid", type=int, default=300)
    t.add_argument("--processes", type=int, default=4)
    e = sub.add_parser("eval")
    e.add_argument("root", type=Path)
    e.add_argument("split", choices=("valid", "test", "team"))
    e.add_argument("--name", required=True, help="method name, e.g. ft2b_ft3")
    e.add_argument("--pretrained", action="store_true", help="English models; default: fine-tuned ($SEPID_FINETUNED_CKPT*)")
    e.add_argument("--bisect", action="store_true", help="4 speakers: split 2+2 with the 2-speaker model")
    e.add_argument("--n-src", type=int, nargs="+", default=[2, 3, 4], choices=(2, 3, 4))
    e.add_argument("--processes", type=int, default=2, help="about 1.5 GB RAM each")
    r = sub.add_parser("report")
    r.add_argument("split", choices=("valid", "test", "team"))
    r.add_argument("--baseline", default="pretrained")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.cv_dir, a.out, processes=a.processes)
    elif a.cmd == "build-train":
        build_train(a.cv_dir, a.out, a.n_src, {"train": a.train, "valid": a.valid}, processes=a.processes)
    elif a.cmd == "eval":
        evaluate_split(a.root, a.split, a.n_src, a.name, not a.pretrained, a.processes, a.bisect)
    else:
        print(report(a.split, a.baseline).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
