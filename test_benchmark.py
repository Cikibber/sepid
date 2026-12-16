"""Checks for the balanced IndoMix benchmark (voice classes, balanced plans, scoring, label confidence)."""
from collections import Counter

import numpy as np
import pytest

from sepid2 import benchmark as bm

SR = 16000
RNG = np.random.default_rng(0)


def _pool(n_f=5, n_m=5, n_clips=4):
    return {f"{g}{i}": [{"client_id": f"{g}{i}", "path": f"{g}{i}_{k}", "gender": g, "sentence": f"{g}{i}{k}"}
                        for k in range(n_clips)]
            for g, n in (("F", n_f), ("M", n_m)) for i in range(n)}


@pytest.mark.parametrize("label, f0, expected", [
    ("U", 220.0, "F"), ("U", 120.0, "M"), ("U", 170.0, None), ("U", None, None),
    ("F", 220.0, "F"), ("F", 170.0, "F"), ("F", None, "F"), ("F", 100.0, None),  # label contradicted by pitch
    ("M", 120.0, "M"), ("M", 170.0, "M"), ("M", 294.0, None)])
def test_voice_class_uses_the_label_and_pitch_only_for_unlabelled_speakers(label, f0, expected):
    assert bm.voice_class(label, f0) == expected


def test_combos_cover_every_gender_mix():
    assert bm.combos(2) == ["FF", "FM", "MM"]
    assert bm.combos(4) == ["FFFF", "FFFM", "FFMM", "FMMM", "MMMM"]


def test_balanced_plans_have_equal_counts_distinct_speakers_and_sentences():
    plans = bm.plan_balanced(_pool(), n_src=3, per_combo=6, rng=np.random.default_rng(1))
    assert Counter("".join(sorted(c["gender"] for c in p)) for p in plans) == {c: 6 for c in bm.combos(3)}
    assert all(len({c["client_id"] for c in p}) == 3 and len({c["sentence"] for c in p}) == 3 for p in plans)


def test_balanced_plans_skip_combos_without_enough_speakers():
    plans = bm.plan_balanced(_pool(n_f=1), n_src=2, per_combo=3, rng=np.random.default_rng(1))
    assert {"".join(sorted(c["gender"] for c in p)) for p in plans} == {"FM", "MM"}


def test_enrollment_clips_are_never_used_in_mixtures():
    pool = {**_pool(), "single": [{"client_id": "single", "path": "x", "gender": "F", "sentence": "x"}]}
    enroll, mix = bm.reserve_enrollment(pool, np.random.default_rng(0))
    assert "single" not in mix and "single" not in enroll  # cannot both enroll and speak
    for s in mix:
        assert mix[s] and enroll[s]
        assert not {c["path"] for c in mix[s]} & {c["path"] for c in enroll[s]}


def test_score_finds_the_best_order_and_reports_the_gain():
    refs = RNG.standard_normal((2, SR))
    mix = refs.sum(0)
    gain, owner = bm.score(refs[::-1] + 0.01 * RNG.standard_normal((2, SR)), refs, mix)
    assert owner == [1, 0]
    assert gain > 30
    same, _ = bm.score(np.stack([mix, mix]), refs, mix)
    assert same == pytest.approx(0.0, abs=1e-6)


def test_summary_reports_each_combo_and_the_paired_difference():
    rows = [{"id": f"m{i}", "n_src": 2, "combo": c, "speakers": f"{c}{i}", "method": m, "si_snri": g}
            for c in ("FF", "MM") for i in range(5) for m, g in (("a", 5.0), ("b", 7.0))]
    text = "\n".join(bm.summarize(rows, "a"))
    assert "FF" in text and "MM" in text and "+2.00 [+2.00, +2.00]" in text


def test_a_silent_stream_is_punished_not_rewarded():
    refs = RNG.standard_normal((2, SR))
    gain, _ = bm.score(np.stack([refs[0], np.zeros(SR)]), refs, refs.sum(0))
    perfect, _ = bm.score(refs, refs, refs.sum(0))
    assert gain < perfect / 2
    dead, _ = bm.score(np.zeros((2, SR)), refs, refs.sum(0))
    assert dead < -20


def test_summary_marks_conditions_a_method_was_not_run_on():
    row = {"id": "m", "speakers": "a b", "si_snri": 5.0}
    rows = [{**row, "n_src": n, "combo": c, "method": m}
            for n, c, m in ((2, "FF", "a"), (3, "FFF", "a"), (2, "FF", "b"))]
    lines = bm.summarize(rows, "a")
    assert any("FFF" in line and "n/a" in line for line in lines)


def test_judge_labels_follows_the_true_owner_and_counts_silent_streams_as_wrong(monkeypatch):
    profiles = {"ana": np.array([1.0, 0, 0]), "budi": np.array([0, 1.0, 0]), "extra": np.array([0, 0, 1.0])}

    def fake_embed(x):
        if not x.any():
            raise ValueError("silent")
        return profiles[{1: "ana", 2: "budi", 3: "extra"}[int(x[0])]]

    monkeypatch.setattr(bm, "embed", fake_embed)
    swapped = np.stack([np.full(4, 2.0), np.full(4, 1.0)])
    assert bm.judge_labels(swapped, [1, 0], ["ana", "budi"], profiles) == ([True, True], [1.0, 1.0])
    assert bm.judge_labels(swapped, [0, 1], ["ana", "budi"], profiles)[0] == [False, False]
    assert bm.judge_labels(np.stack([np.full(4, 3.0), np.zeros(4)]), [0, 1], ["ana", "budi"], profiles) == (
        [False, False], [1.0, bm.SILENT_MARGIN])


def test_confidence_table_counts_flagged_and_caught_labels():
    rows = [{"labels_ok": "1 0", "margins": "0.5 0.02"}, {"labels_ok": "1 1", "margins": "0.4 0.07"}]
    text = "\n".join(bm.confidence_table(rows))
    assert "correct 75.0%" in text
    assert "| 0.05 | 25.0% | 100.0% | 100.0% |" in text
    assert "| 0.10 | 50.0% | 100.0% | 100.0% |" in text


def test_build_train_is_balanced_and_uses_no_test_speaker(monkeypatch, tmp_path):
    pools = {"train": _pool(), "valid": {f"v{k}": v for k, v in _pool().items()}, "test": {"t": []}}
    seen = {}
    monkeypatch.setattr(bm, "read_clips", lambda p: [])
    monkeypatch.setattr(bm, "split_speakers", lambda c, s: {})
    monkeypatch.setattr(bm, "split_clips", lambda c, s: pools)
    monkeypatch.setattr(bm, "classify_pool", lambda pool, clips, processes: pool)
    monkeypatch.setattr(bm, "_write_split", lambda plans, clips, out, split, *a: seen.setdefault(split, plans) and len(plans))
    bm.build_train(tmp_path, tmp_path / "out", n_src=4, sizes={"train": 50, "valid": 10}, processes=1)
    assert set(seen) == {"train", "valid"}
    for split, per in (("train", 10), ("valid", 2)):
        assert Counter("".join(sorted(c["gender"] for c in p)) for p in seen[split]) == {c: per for c in bm.combos(4)}


def test_build_train_stops_when_a_voice_combination_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(bm, "read_clips", lambda p: [])
    monkeypatch.setattr(bm, "split_speakers", lambda c, s: {})
    monkeypatch.setattr(bm, "split_clips", lambda c, s: {"train": _pool(n_f=3)})  # FFFF is impossible
    monkeypatch.setattr(bm, "classify_pool", lambda pool, clips, processes: pool)
    with pytest.raises(SystemExit, match="FFFF"):
        bm.build_train(tmp_path, tmp_path / "out", n_src=4, sizes={"train": 50}, processes=1)


def test_summary_gives_no_interval_for_a_single_group_of_people():
    rows = [{"id": str(i), "n_src": "2", "combo": "FF", "speakers": "a b", "method": m, "si_snri": v}
            for i in range(3) for m, v in (("x", i), ("y", i + 1))]
    assert "+1.00 (one group, no CI)" in "\n".join(bm.summarize(rows, "x"))


def test_evaluate_row_to_report_end_to_end(monkeypatch, tmp_path):
    """One 2-speaker mixture, a perfect separator, and embeddings that name each voice by its pitch."""
    import csv

    import soundfile as sf

    t = np.arange(2 * SR) / SR
    tones = {s: 0.1 * np.sin(2 * np.pi * f * t) for s, f in (("a", 300), ("b", 700), ("c", 1500), ("d", 3000))}
    folder, enroll = tmp_path / "2spk", tmp_path / "team" / "enroll"
    folder.mkdir()
    enroll.mkdir(parents=True)
    for s, x in tones.items():
        sf.write(enroll / f"{s}.wav", x, SR, subtype="FLOAT")
    for name, x in (("mix", tones["a"] + tones["b"]), ("s1", tones["a"]), ("s2", tones["b"])):
        sf.write(folder / f"{name}.wav", x, SR, subtype="FLOAT")
    row = {"ID": "m0", "mix_wav": "mix.wav", "s1_wav": "s1.wav", "s2_wav": "s2.wav", "genders": "MF", "speakers": "a b"}

    def fake_embed(x):
        spectrum = np.abs(np.fft.rfft(x, SR))[[300, 700, 1500, 3000]]
        return spectrum / np.linalg.norm(spectrum)

    bm._profile.cache_clear()
    monkeypatch.setattr(bm, "embed", fake_embed)
    monkeypatch.setattr(bm, "separate", lambda mix, n, finetuned, bisect: np.stack([tones["b"], tones["a"]]))
    monkeypatch.setattr(bm, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "results").mkdir()
    got = bm._evaluate_row(row, folder, enroll, "pretrained", finetuned=False)
    bm._profile.cache_clear()
    assert got["combo"] == "FM" and got["weights"] == "pretrained" and got["labels_ok"] == "1 1"
    assert got["si_snri"] > 30 and min(float(m) for m in got["margins"].split()) > 0.9

    with (tmp_path / "results" / "team_2spk_pretrained.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(got))
        w.writeheader()
        w.writerow(got)
    text = bm.report("team", "pretrained").read_text(encoding="utf-8")
    assert "team recordings" in text and "| 2 | FM | 1 | 2 |" in text and "correct 100.0%" in text
    with pytest.raises(SystemExit, match="other"):
        bm.report("team", "other")


def test_build_writes_enrollment_and_mixtures_for_valid_and_test(monkeypatch, tmp_path):
    import soundfile as sf

    (tmp_path / "clips").mkdir()
    pools = {}
    for split in ("valid", "test"):
        pools[split] = {f"{split}{k}": [{**c, "client_id": f"{split}{k}", "path": f"{split}{c['path']}.wav"} for c in v]
                        for k, v in _pool(n_f=2, n_m=2, n_clips=3).items()}
        for clips in pools[split].values():
            for c in clips:
                sf.write(tmp_path / "clips" / c["path"], 0.1 * RNG.standard_normal(2 * SR), SR)
    monkeypatch.setattr(bm, "read_clips", lambda p: [])
    monkeypatch.setattr(bm, "split_speakers", lambda c, s: {})
    monkeypatch.setattr(bm, "split_clips", lambda c, s: pools)
    monkeypatch.setattr(bm, "classify_pool", lambda pool, clips, processes: pool)
    monkeypatch.setattr(bm, "PER_COMBO", {2: 2})
    bm.build(tmp_path, tmp_path / "out", processes=1)
    for split in ("valid", "test"):
        assert len(list((tmp_path / "out" / split / "enroll").glob("*.wav"))) == 4
        assert len((tmp_path / "out" / "2spk" / f"{split}.csv").read_text().splitlines()) == 1 + 3 * 2
