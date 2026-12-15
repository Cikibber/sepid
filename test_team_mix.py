"""Checks for the team benchmark (own recordings turned into balanced mixtures)."""
import csv
import json

import numpy as np
import pytest
import soundfile as sf

from sepid2 import team_mix as tm

SR = 16000


def _speechlike(seconds, rng):
    return 0.1 * rng.standard_normal(int(seconds * SR))


@pytest.fixture
def people(tmp_path):
    rng = np.random.default_rng(0)
    out = {}
    for code, gender in (("P1", "M"), ("P2", "M"), ("P3", "F"), ("P4", "F")):
        takes = []
        for k in range(3):
            path = tmp_path / f"secretname_{code}_{k}.wav"
            sf.write(path, _speechlike(12, rng), SR)
            takes.append({"path": str(path), "text": f"{code}-{k}"})
        out[code] = {"gender": gender, "enroll": takes[0], "takes": takes[1:]}
    path = tmp_path / "people.json"
    path.write_text(json.dumps(out))
    return path


def test_windows_do_not_overlap_and_skip_pauses():
    rng = np.random.default_rng(0)
    x = np.concatenate([_speechlike(5, rng), np.zeros(5 * SR), _speechlike(7, rng)])
    got = tm.speech_windows(x)
    assert len(got) == 2  # the silent window and the 2 s tail are dropped
    assert np.array_equal(got[0], x[:5 * SR]) and np.array_equal(got[1], x[10 * SR:15 * SR])


def test_build_writes_balanced_mixtures_in_the_benchmark_layout(people, tmp_path):
    out = tmp_path / "team"
    tm.build(people, out, per_combo={2: 4})
    with (out / "2spk" / "team.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted("".join(sorted(r["genders"])) for r in rows) == ["FF"] * 4 + ["FM"] * 4 + ["MM"] * 4
    assert {p.stem for p in (out / "team" / "enroll").glob("*.wav")} == {"P1", "P2", "P3", "P4"}
    for r in rows:
        mix = sf.read(out / "2spk" / r["mix_wav"])[0]
        refs = sum(sf.read(out / "2spk" / r[f"s{k}_wav"])[0] for k in (1, 2))
        assert np.abs(mix - refs).max() < 1e-3


def test_build_never_writes_a_name(people, tmp_path):
    out = tmp_path / "team"
    tm.build(people, out, per_combo={2: 2})
    assert "secretname" not in (out / "2spk" / "team.csv").read_text()
    assert not [p for p in out.rglob("*") if "secretname" in p.name]


def test_build_refuses_enrollment_that_is_also_a_mixture_take(people, tmp_path):
    data = json.loads(people.read_text())
    data["P1"]["takes"].append(data["P1"]["enroll"])
    people.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="P1"):
        tm.build(people, tmp_path / "team", per_combo={2: 1})


@pytest.mark.parametrize("change, message", [
    (lambda p: p.update(gender="U"), "gender"),
    (lambda p: p.update(takes=[]), "window"),
    (lambda p: p["takes"][0].update(text=p["enroll"]["text"]), "enrollment")])
def test_build_refuses_unusable_people(people, tmp_path, change, message):
    data = json.loads(people.read_text())
    change(data["P1"])
    people.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match=f"P1.*{message}"):
        tm.build(people, tmp_path / "team", per_combo={2: 1})
