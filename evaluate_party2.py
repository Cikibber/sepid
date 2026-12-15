"""2- or 3-speaker check on the party recordings: pretrained vs IndoMix fine-tuned SepFormer.

Every party mixture holds 4 equal-loudness room recordings (data/party/mixNNN/s_*.wav). Each speaker
subset of size n (6 pairs, or 4 triples) is summed into an n-speaker mix (equal loudness), separated with
the n-source model, labeled by ECAPA against the subset's n enrollment profiles (chance = 1/n), and
scored like evaluate_party.py.

Run: python evaluate_party2.py [--n-src 3]   (after make_mix_party.py)
"""
import argparse
import csv
import json
import logging
from itertools import combinations

import numpy as np

import evaluate_party
from evaluate_party import label_truth, load_mixture, order_by_profile, paired_ci, score, selection_accuracy
from sepid2.separate import separate


def variants(n_src: int) -> dict[str, bool]:
    """Method name -> finetuned, e.g. {"sepformer2": False, "sepformer2_ft": True}."""
    return {f"sepformer{n_src}": False, f"sepformer{n_src}_ft": True}


VARIANTS = variants(2)

log = logging.getLogger("evaluate_party2")


def evaluate_pair(pair_id: str, refs: np.ndarray, pair: list[str], profiles: dict[str, np.ndarray]) -> list[dict]:
    """Rows for one n-speaker mix (refs summed, n = len(pair)), one per variant and speaker, with gains."""
    n_src, mix = len(pair), refs.sum(0)
    base = {r["speaker"]: r for r in score(np.tile(mix, (n_src, 1)), refs, pair)}
    rows = []
    for name, finetuned in variants(n_src).items():
        ests = order_by_profile(separate(mix, n_src, finetuned=finetuned), profiles, pair)
        owner, quality = label_truth(ests, refs)
        for j, r in enumerate(score(ests, refs, pair)):  # row j = the stream ECAPA called pair[j]
            rows.append({"id": pair_id, "method": name, **r,
                         "sdri": r["sdr"] - base[r["speaker"]]["sdr"],
                         "si_snri": r["si_snr"] - base[r["speaker"]]["si_snr"],
                         "label_ok": None if owner[j] is None else owner[j] == j,
                         "owner_si_snr": quality[j]})
    return rows


def summarize_pairs(rows: list[dict], n_src: int = 2) -> list[str]:
    """Markdown: mean ± std gains and selection accuracy per variant, then the paired fine-tune gain."""
    pretrained, tuned = variants(n_src)
    lines = ["| method | SI-SNRi | SDRi | selection |", "|---|---|---|---|"]
    for m in (pretrained, tuned):
        g = [r for r in rows if r["method"] == m]
        hits, n = selection_accuracy(rows, m)
        lines.append(f"| {m} | " + " | ".join(f"{np.mean([r[k] for r in g]):6.2f} ± {np.std([r[k] for r in g]):4.2f}"
                                               for k in ("si_snri", "sdri")) + f" | {hits}/{n} = {hits / n:.0%} |")
    lines.append("")
    for metric in ("si_snr", "sdr"):
        mean, lo, hi = paired_ci(rows, tuned, pretrained, metric)
        lines.append(f"- fine-tuned minus pretrained, {metric}: {mean:+.2f} dB [{lo:+.2f}, {hi:+.2f}] "
                     "(95% bootstrap CI over subsets)")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-src", type=int, choices=(2, 3), default=2)
    n_src = ap.parse_args().n_src
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    party = evaluate_party.PARTY_DIR
    meta_path = party / "meta.json"
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing, run make_mix_party.py first")
    meta = json.loads(meta_path.read_text())
    speakers = meta["speakers"]
    profiles = evaluate_party.speaker_profiles(tuple(speakers))
    rows = []
    for m in meta["mixtures"]:
        _, refs = load_mixture(m["id"], speakers)
        for idx in combinations(range(len(speakers)), n_src):
            subset = [speakers[i] for i in idx]
            rows += evaluate_pair("_".join([m["id"], *subset]), refs[list(idx)], subset,
                                  {s: profiles[s] for s in subset})
        log.info("scored %s", m["id"])
    with (party / f"results_{n_src}spk.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n_subsets = len({r["id"] for r in rows})
    per_mix = n_subsets // len(meta["mixtures"])
    lines = [f"# {n_src}-speaker separation on the party recordings", "",
             f"{n_subsets} subsets ({len(meta['mixtures'])} mixtures x {per_mix} speaker subsets, equal loudness). "
             "Mean ± std over speaker-subset rows. Selection: ECAPA label vs true owner (one-to-one SI-SNR), "
             f"chance = {1 / n_src:.0%}.", ""]
    lines += summarize_pairs(rows, n_src)
    lines += ["", "Notes:", "- Subsets reuse the same short recordings across mixtures: rows are "
              "correlated, so the CI is optimistic.",
              "- 8 kHz models: content above 4 kHz counts as error against the 16 kHz references."]
    (party / f"results_{n_src}spk.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("\n".join(lines))


if __name__ == "__main__":
    main()
