"""Phase 6: results report, SDRi chart and blind listening-test export.

Reads data/mixtures/results.csv (from evaluate.py) and meta.json (from make_mix.py) and writes
  data/mixtures/results.md          per-method tables, improvement over mixture, paired comparisons
  data/mixtures/sdr_improvement.png grouped bars of SDRi per input SIR
  data/listening/ (with --listening) blind MOS sheet + answer key

Mixtures are NOT independent: every target segment appears in DRAWS_PER_SEGMENT * len(SIR_LEVELS_DB)
mixtures. Method comparisons therefore average per target segment before bootstrapping.

Run: python report.py [--listening]   (after evaluate.py)
"""
import argparse
import csv
import json
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from make_mix import DRAWS_PER_SEGMENT, MIX_DIR, PEAK_TARGET, SEED, SIR_LEVELS_DB  # noqa: E402

RESULTS_CSV = MIX_DIR / "results.csv"
META_JSON = MIX_DIR / "meta.json"
RESULTS_MD = MIX_DIR / "results.md"
PLOT_PNG = MIX_DIR / "sdr_improvement.png"
LISTEN_DIR = Path("data/listening")

METRICS = ("sdr", "sir", "sar", "si_snr")
LOWER_BOUND, UPPER_BOUND, BASELINE = "mixture", "oracle_irm", "nmf_supervised"
COMPARE_METRICS = ("sdr", "si_snr")
N_BOOT = 2000
CI_PCT = (2.5, 97.5)
SAMPLE_RATE = 16000
PLOT_DPI = 200
PCM16_MARGIN = 2 / 32768  # keeps 16-bit rounding from exceeding PEAK_TARGET
# Okabe-Ito colour-blind-safe palette
PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442")

log = logging.getLogger("report")


def load_results(csv_path: Path) -> list[dict]:
    if not Path(csv_path).exists():
        raise SystemExit(f"{csv_path} missing, run evaluate.py first")
    with Path(csv_path).open(newline="") as fh:
        rows = [{**r, "sir_db": float(r["sir_db"]), **{k: float(r[k]) for k in METRICS}}
                for r in csv.DictReader(fh)]
    if len({(r["id"], r["method"]) for r in rows}) != len(rows):
        raise SystemExit(f"{csv_path}: duplicate (id, method) rows, re-run evaluate.py")
    bad = [r for r in rows if not all(np.isfinite(r[k]) for k in METRICS if k != "sar")]
    if bad:
        raise SystemExit(f"{csv_path}: non-finite metrics in {[(r['id'], r['method']) for r in bad]}")
    return rows


def method_order(rows: list[dict]) -> list[str]:
    """mixture first, oracle_irm last, others in order of appearance."""
    seen = list(dict.fromkeys(r["method"] for r in rows))
    mid = [m for m in seen if m not in (LOWER_BOUND, UPPER_BOUND)]
    return [m for m in (LOWER_BOUND,) if m in seen] + mid + [m for m in (UPPER_BOUND,) if m in seen]


def _mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))


def summarize(rows: list[dict]) -> dict:
    """(method, sir_db) -> {n, sdr/sir/sar/si_snr: (mean, std), delta_sdr, delta_si_snr: (mean, std)}.

    Deltas are method minus 'mixture' on the same mixture id (SDRi / SI-SNRi); std is population std.
    """
    base = {r["id"]: r for r in rows if r["method"] == LOWER_BOUND}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["sir_db"])].append(r)
    summary = {}
    for method in method_order(rows):
        for sir in sorted({s for (m, s) in groups if m == method}):
            g = groups[(method, sir)]
            stats = {"n": len(g), **{k: _mean_std([r[k] for r in g]) for k in METRICS}}
            paired = [(r, base[r["id"]]) for r in g if r["id"] in base]
            for key, metric in (("delta_sdr", "sdr"), ("delta_si_snr", "si_snr")):
                stats[key] = _mean_std([r[metric] - b[metric] for r, b in paired]) if paired else (np.nan, np.nan)
            summary[(method, sir)] = stats
    return summary


def paired_diff(rows: list[dict], meta: dict, method_a: str, method_b: str, metric: str
                ) -> tuple[float, float, float, int]:
    """Mean of (a - b) over target segments with a 95% bootstrap CI over segments.

    Per-mixture differences are averaged within each target segment (target_start_s), because
    mixtures sharing a segment are not independent; the segment is the resampling unit.
    """
    segment = {m["id"]: m["target_start_s"] for m in meta["mixtures"]}
    val = {(r["id"], r["method"]): r[metric] for r in rows}
    per_seg = defaultdict(list)
    for mid, seg in segment.items():
        if (mid, method_a) in val and (mid, method_b) in val:
            per_seg[seg].append(val[(mid, method_a)] - val[(mid, method_b)])
    if not per_seg:
        raise SystemExit(f"no paired mixtures for {method_a} vs {method_b}")
    diffs = np.array([np.mean(v) for v in per_seg.values()])
    rng = np.random.default_rng(SEED)
    boots = diffs[rng.integers(0, len(diffs), size=(N_BOOT, len(diffs)))].mean(axis=1)
    lo, hi = np.percentile(boots, CI_PCT)
    return float(diffs.mean()), float(lo), float(hi), len(diffs)


def compute_comparisons(rows: list[dict], meta: dict, baseline: str = BASELINE) -> list[dict]:
    """Each non-bound method vs baseline, per metric in COMPARE_METRICS."""
    out = []
    for method in method_order(rows):
        if method in (LOWER_BOUND, UPPER_BOUND, baseline):
            continue
        for metric in COMPARE_METRICS:
            mean, lo, hi, n = paired_diff(rows, meta, method, baseline, metric)
            out.append({"method": method, "baseline": baseline, "metric": metric,
                        "mean": mean, "lo": lo, "hi": hi, "n_segments": n})
    return out


def _fmt(stat: tuple[float, float]) -> str:
    return f"{stat[0]:.2f} ± {stat[1]:.2f}"


def _table(summary: dict, columns: list[tuple[str, str]]) -> list[str]:
    head = ["method", "SIR_in", "n"] + [label for label, _ in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for (method, sir), s in summary.items():
        cells = [method, f"{sir:+.0f}", str(s["n"])] + [_fmt(s[key]) for _, key in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_markdown(summary: dict, comparisons: list[dict], path: Path) -> None:
    lines = ["# Separation results", "", "## Metrics (mean ± std over mixtures, dB)", "",
             *_table(summary, [("SDR", "sdr"), ("SIR", "sir"), ("SAR", "sar"), ("SI-SNR", "si_snr")]),
             "", "## Improvement over the unprocessed mixture", "",
             *_table(summary, [("SDRi", "delta_sdr"), ("SI-SNRi", "delta_si_snr")]),
             "", f"## Comparison vs {BASELINE} (baseline)", ""]
    if not comparisons:
        lines.append("No methods to compare against the baseline yet.")
    else:
        lines += ["Mean difference per target segment with 95% bootstrap CI over segments "
                  f"({N_BOOT} resamples).", "",
                  "| method | metric | mean diff (dB) | 95% CI | segments | |", "|---|---|---|---|---|---|"]
        for c in comparisons:
            flag = "CI excludes 0" if c["lo"] > 0 or c["hi"] < 0 else ""
            lines.append(f"| {c['method']} | {c['metric']} | {c['mean']:+.2f} | "
                         f"[{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['n_segments']} | {flag} |")
    lines += ["", "## Note", "",
              f"- `{LOWER_BOUND}` is the lower bound (no processing). `{UPPER_BOUND}` is the upper bound "
              "for ratio-mask methods only, not an absolute ceiling.",
              f"- n counts mixtures, which are not independent: each target segment appears in "
              f"{DRAWS_PER_SEGMENT * len(SIR_LEVELS_DB)} mixtures. Comparisons above resample whole "
              "segments to account for this.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def plot(summary: dict, path: Path) -> None:
    methods = [m for m in dict.fromkeys(m for m, _ in summary) if m != LOWER_BOUND]
    sirs = sorted({s for _, s in summary})
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(methods):
        pts = [summary.get((m, s), {}).get("delta_sdr", (np.nan, np.nan)) for s in sirs]
        xs = np.arange(len(sirs)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(xs, [p[0] for p in pts], width, yerr=[p[1] for p in pts], capsize=3,
               color=PALETTE[i % len(PALETTE)], label=m, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sirs)), [f"{s:+.0f}" for s in sirs])
    ax.set_xlabel("Input SIR (dB)")
    ax.set_ylabel("SDR improvement, SDRi (dB)")
    ax.set_title("SDR improvement over the mixture (mean ± std)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def _write_wav(path: Path, x: np.ndarray, normalize: bool) -> None:
    if normalize:
        x = x * ((PEAK_TARGET - PCM16_MARGIN) / max(float(np.abs(x).max()), 1e-12))
    sf.write(path, x, SAMPLE_RATE, subtype="PCM_16")


def export_listening(methods: dict, ids: list[str], out_dir: Path = LISTEN_DIR,
                     sir_by_id: dict | None = None) -> None:
    """Copy references, write each method's peak-normalized estimate, and a blind MOS sheet + key."""
    out_dir = Path(out_dir)
    if sir_by_id is None:
        meta = json.loads(META_JSON.read_text()) if META_JSON.exists() else {"mixtures": []}
        sir_by_id = {m["id"]: m["sir_db"] for m in meta["mixtures"]}
    rng = random.Random(SEED)
    (out_dir / "blind").mkdir(parents=True, exist_ok=True)
    sheet, key = [], []
    for mid in ids:
        src = MIX_DIR / mid
        (out_dir / mid).mkdir(exist_ok=True)
        for name in ("mix", "target"):
            shutil.copy(src / f"{name}.wav", out_dir / mid / f"{name}.wav")
        mix, tgt, itf = (sf.read(src / f"{n}.wav", dtype="float64")[0] for n in ("mix", "target", "interference"))
        order = list(methods)
        rng.shuffle(order)
        for label, name in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", order):
            est = methods[name](mix, tgt, itf)[0]
            _write_wav(out_dir / mid / f"{name}.wav", est, normalize=True)
            blind = f"blind/{mid}_{label}.wav"
            shutil.copy(out_dir / mid / f"{name}.wav", out_dir / blind)
            sheet.append({"listener": "", "mixture_id": mid, "sir_db": sir_by_id.get(mid, ""),
                          "method": label, "clip_file": blind, "mos_1to5": "", "comments": ""})
            key.append({"mixture_id": mid, "blind_label": label, "method": name})
    rng.shuffle(sheet)
    for fname, data in (("mos_sheet.csv", sheet), ("answer_key.csv", key)):
        with (out_dir / fname).open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    log.info("listening set: %d clips for %d mixtures in %s/", len(sheet), len(ids), out_dir)


def first_id_per_sir(meta: dict) -> list[str]:
    first = {}
    for m in meta["mixtures"]:
        first.setdefault(m["sir_db"], m["id"])
    return [first[s] for s in sorted(first)]


def listening_methods() -> dict:
    import evaluate  # heavy imports (librosa, mir_eval), only needed for --listening
    return {k: v for k, v in evaluate.METHODS.items() if k != LOWER_BOUND}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listening", action="store_true", help="also export the blind listening set")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = load_results(RESULTS_CSV)
    if not META_JSON.exists():
        raise SystemExit(f"{META_JSON} missing, run make_mix.py first")
    meta = json.loads(META_JSON.read_text())
    summary = summarize(rows)
    write_markdown(summary, compute_comparisons(rows, meta), RESULTS_MD)
    plot(summary, PLOT_PNG)
    log.info("wrote %s and %s", RESULTS_MD, PLOT_PNG)
    if args.listening:
        export_listening(listening_methods(), first_id_per_sir(meta), LISTEN_DIR)


if __name__ == "__main__":
    main()
