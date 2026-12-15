"""Checks for the IndoMix generator (Common Voice Indonesian -> speaker-disjoint multi-talker mixtures)."""
import csv
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from sepid2 import indomix

SR = 16000
RNG = np.random.default_rng(0)


def voice(f0: float, seconds: float = 3.0, sr: int = 48000) -> np.ndarray:
    t = np.arange(int(sr * seconds)) / sr
    gate = (np.sin(2 * np.pi * 3 * t) > -0.5).astype(float)
    x = 0.2 * sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6)) * gate
    pad = np.zeros(sr // 2)  # leading/trailing silence, as in real Common Voice clips
    return np.concatenate([pad, x + 1e-4 * RNG.standard_normal(len(t)), pad])


@pytest.fixture
def cv_dir(tmp_path):
    """Fake Common Voice layout: validated.tsv + clips/*.wav, 30 speakers x 3 clips, mixed genders."""
    (tmp_path / "clips").mkdir()
    rows = []
    for spk in range(30):
        gender = ["male_masculine", "female_feminine", "male", "female"][spk % 4]
        for k in range(3):
            name = f"cv_{spk}_{k}.wav"
            sf.write(tmp_path / "clips" / name, voice(100 + 8 * spk + k), 48000)
            rows.append({"client_id": f"spk{spk:02d}", "path": name, "sentence": f"kalimat {spk}-{k}", "gender": gender})
    with (tmp_path / "validated.tsv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_read_clips_normalizes_gender_labels(cv_dir):
    clips = indomix.read_clips(cv_dir / "validated.tsv")
    assert len(clips) == 90
    assert {c["gender"] for c in clips} == {"M", "F"}


def test_split_speakers_is_disjoint_complete_and_deterministic(cv_dir):
    clips = indomix.read_clips(cv_dir / "validated.tsv")
    a = indomix.split_speakers(clips, seed=1)
    b = indomix.split_speakers(clips, seed=1)
    assert a == b
    sets = [set(a[s]) for s in ("train", "valid", "test")]
    assert all(s for s in sets)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert set().union(*sets) == {c["client_id"] for c in clips}


def test_split_speakers_refuses_too_few_speakers(cv_dir):
    clips = [c for c in indomix.read_clips(cv_dir / "validated.tsv") if c["client_id"] in ("spk00", "spk01")]
    with pytest.raises(ValueError):
        indomix.split_speakers(clips, seed=0)


def test_plan_mixtures_never_repeats_a_speaker_in_one_mixture(cv_dir):
    clips = indomix.read_clips(cv_dir / "validated.tsv")
    by_spk = indomix.group_by_speaker(clips)
    plans = indomix.plan_mixtures(by_spk, n_src=4, n_mix=50, rng=np.random.default_rng(2))
    assert len(plans) == 50
    assert all(len({c["client_id"] for c in p}) == 4 for p in plans)


def test_mix_sources_hits_levels_truncates_to_shortest_and_never_clips():
    srcs = [RNG.standard_normal(SR * 3), RNG.standard_normal(SR * 2)]
    mix, scaled = indomix.mix_sources(srcs, levels_db=[-25.0, -30.0])
    assert len(mix) == SR * 2 and all(len(s) == SR * 2 for s in scaled)
    assert np.allclose(mix, np.sum(scaled, axis=0))
    assert np.abs(mix).max() <= indomix.PEAK_LIMIT + 1e-9
    gap = indomix.active_rms_db(scaled[0], SR) - indomix.active_rms_db(scaled[1], SR)
    assert gap == pytest.approx(5.0, abs=0.5)


def test_build_writes_wavs_and_speechbrain_csv(cv_dir, tmp_path):
    out = tmp_path / "indomix"
    indomix.build(cv_dir, out, n_srcs=(2, 3), sizes={"train": 4, "valid": 2, "test": 2}, sr=8000, seed=3)
    for split in ("train", "valid", "test"):
        with (out / "8k" / "3spk" / f"{split}.csv").open() as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == {"train": 4, "valid": 2, "test": 2}[split]
        r = rows[0]
        assert set(r) >= {"ID", "duration", "mix_wav", "s1_wav", "s2_wav", "s3_wav", "genders", "speakers"}
        base = out / "8k" / "3spk"
        mix, sr = sf.read(base / r["mix_wav"])
        assert sr == 8000 and len(mix) == round(float(r["duration"]) * 8000)
        assert np.allclose(mix, sum(sf.read(base / r[f"s{k}_wav"])[0] for k in (1, 2, 3)), atol=1e-3)
    meta = (out / "8k" / "split_speakers.json").read_text()
    assert "train" in meta and "test" in meta


def test_split_clips_drops_valid_and_test_clips_whose_sentence_is_read_in_train():
    clips = [{"client_id": "tr", "path": "a", "gender": "F", "sentence": "sama"},
             {"client_id": "te", "path": "b", "gender": "F", "sentence": "sama"},
             {"client_id": "te", "path": "c", "gender": "F", "sentence": "beda"},
             {"client_id": "te2", "path": "d", "gender": "M", "sentence": "sama"}]
    pools = indomix.split_clips(clips, {"train": ["tr"], "valid": [], "test": ["te", "te2"]})
    assert [c["path"] for c in pools["test"]["te"]] == ["c"]
    assert "te2" not in pools["test"]  # speaker left with no clips is dropped
    assert [c["path"] for c in pools["train"]["tr"]] == ["a"]


def test_plan_mixtures_never_puts_one_sentence_twice_in_a_mixture():
    by_spk = {f"s{i}": [{"client_id": f"s{i}", "path": f"{i}{k}", "sentence": f"t{k}"} for k in range(2)]
              for i in range(4)}
    plans = indomix.plan_mixtures(by_spk, n_src=2, n_mix=40, rng=np.random.default_rng(0))
    assert all(len({c["sentence"] for c in p}) == 2 for p in plans)


def test_csv_paths_are_relative_so_the_dataset_can_move(cv_dir, tmp_path):
    out = tmp_path / "indomix"
    indomix.build(cv_dir, out, n_srcs=(2,), sizes={"train": 2, "valid": 1, "test": 1}, sr=8000, seed=4)
    with (out / "8k" / "2spk" / "test.csv").open() as fh:
        row = next(csv.DictReader(fh))
    assert not Path(row["mix_wav"]).is_absolute()
    moved = tmp_path / "moved"
    out.rename(moved)
    from sepid2.finetune import MixDataset
    mix, srcs, _ = MixDataset(moved / "8k" / "2spk" / "test.csv")[0]
    assert srcs.shape[1] == 2 and len(mix) > 0
