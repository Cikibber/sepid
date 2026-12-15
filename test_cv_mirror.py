"""Tests for sepid2.cv_mirror (offline: fake tars and TSVs, download stubbed)."""
import csv
import io
import tarfile

import pytest

from sepid2 import cv_mirror, indomix

HEADER = "client_id\tpath\tsentence_id\tsentence\tgender\n"


def _make_split(raw, split, names, extra_members=()):
    with tarfile.open(raw / f"{split}.tar", "w") as tf:
        d = tarfile.TarInfo(f"id_{split}_0")
        d.type = tarfile.DIRTYPE
        tf.addfile(d)
        for n in list(names) + list(extra_members):
            data = b"ID3fake"
            info = tarfile.TarInfo(n if "/" in n else f"id_{split}_0/{n}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    rows = "".join(f"spk_{split}\t{n}\ts{n}\tkalimat \"{n}\"\t{'male_masculine' if split != 'dev' else ''}\n"
                   for n in names)
    (raw / f"{split}.tsv").write_text(HEADER + rows, encoding="utf-8")


@pytest.fixture
def raw(tmp_path):
    r = tmp_path / "raw"
    r.mkdir()
    _make_split(r, "train", ["a.mp3", "b.mp3"])
    _make_split(r, "dev", ["c.mp3"])
    _make_split(r, "test", ["d.mp3"])
    return r


def test_prepare_extracts_and_writes_readable_tsv(raw, tmp_path):
    out = tmp_path / "cv"
    assert cv_mirror.prepare(raw, out) == 4
    assert sorted(p.name for p in (out / "clips").iterdir()) == ["a.mp3", "b.mp3", "c.mp3", "d.mp3"]
    clips = indomix.read_clips(out / cv_mirror.OUT_TSV)
    assert [c["path"] for c in clips] == ["a.mp3", "b.mp3", "c.mp3", "d.mp3"]
    assert [c["gender"] for c in clips] == ["M", "M", "U", "M"]
    with (out / cv_mirror.OUT_TSV).open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert row["sentence"] == 'kalimat "a.mp3"'


def test_prepare_flattens_traversal_member_names(raw, tmp_path):
    _make_split(raw, "test", ["d.mp3"], extra_members=["../../evil.mp3"])
    out = tmp_path / "cv"
    cv_mirror.prepare(raw, out)
    assert not (tmp_path / "evil.mp3").exists()
    assert (out / "clips" / "evil.mp3").is_file()


def test_prepare_fails_when_listed_clip_has_no_audio(raw, tmp_path):
    (raw / "dev.tsv").write_text(HEADER + "spk\tmissing.mp3\ts\tx\t\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no audio"):
        cv_mirror.prepare(raw, tmp_path / "cv")


def test_download_skips_existing_and_names_files(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "train.tar").write_bytes(b"x")
    fetched = []
    monkeypatch.setattr(cv_mirror.urllib.request, "urlretrieve",
                        lambda url, dest: (fetched.append(url), dest.write_bytes(b"y")))
    cv_mirror.download(raw)
    assert len(fetched) == 5 and not any(u.endswith("/id_train_0.tar") for u in fetched)
    assert {p.name for p in raw.iterdir()} == {"train.tar", "train.tsv", "dev.tar", "dev.tsv", "test.tar", "test.tsv"}
