"""Fetch Common Voice 22.0 Indonesian from the CC0 Hugging Face mirror and lay it out for IndoMix.

Mozilla no longer lists the per-language Common Voice releases on Mozilla Data Collective, so we use
huggingface.co/datasets/fsicoli/common_voice_22_0 (unofficial, CC0, files as released by Mozilla).
The mirror ships audio only for the train/dev/test splits, so the clip list is train+dev+test.tsv
(12,130 validated clips, 458 speakers) written as available.tsv, not validated.tsv.

    python -m sepid2.cv_mirror <out_dir>        # -> <out_dir>/clips/*.mp3, <out_dir>/available.tsv
"""
from __future__ import annotations

import argparse
import csv
import logging
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

REPO = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main"
SPLITS = ("train", "dev", "test")
OUT_TSV = "available.tsv"

log = logging.getLogger("cv_mirror")


def download(raw_dir: Path, lang: str = "id") -> None:
    """Fetch the split tars and TSVs into raw_dir; files already present are kept."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        for url, dest in ((f"{REPO}/audio/{lang}/{s}/{lang}_{s}_0.tar", raw_dir / f"{s}.tar"),
                          (f"{REPO}/transcript/{lang}/{s}.tsv", raw_dir / f"{s}.tsv")):
            if not dest.exists():
                log.info("fetch %s", url)
                tmp = dest.with_suffix(dest.suffix + ".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(dest)


def _extract_mp3s(tar_path: Path, clips: Path) -> int:
    """Copy only regular .mp3 members, flattened to their basename (no path traversal possible)."""
    n = 0
    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".mp3"):
                (clips / PurePosixPath(m.name).name).write_bytes(tf.extractfile(m).read())
                n += 1
    return n


def prepare(raw_dir: Path, out_dir: Path) -> int:
    """Extract clips and write available.tsv; returns the clip count. Fails if a listed clip is missing."""
    clips = out_dir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    lines: list[str] = []
    for s in SPLITS:
        _extract_mp3s(raw_dir / f"{s}.tar", clips)
        text = (raw_dir / f"{s}.tsv").read_text(encoding="utf-8").splitlines()
        lines += text if not lines else text[1:]  # keep the first header only; rows copied verbatim
        rows.extend(csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE))
    missing = [r["path"] for r in rows if not (clips / r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} listed clips have no audio, e.g. {missing[:3]}")
    (out_dir / OUT_TSV).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("%d clips, %d speakers -> %s", len(rows), len({r['client_id'] for r in rows}), out_dir)
    return len(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--raw", type=Path, help="download cache (default: <out_dir>/raw)")
    a = ap.parse_args()
    raw = a.raw or a.out_dir / "raw"
    download(raw)
    prepare(raw, a.out_dir)


if __name__ == "__main__":
    main()
