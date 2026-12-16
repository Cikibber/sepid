"""Tests for the real-recording CLI (separate + label one phone recording)."""
import json

import numpy as np
import pytest
import soundfile as sf

from sepid2 import try_real

SR = 16000


def test_load_mono16_downmixes_and_resamples(tmp_path):
    path = tmp_path / "phone.wav"
    stereo = np.stack([np.ones(48000) * 0.2, np.ones(48000) * 0.4], axis=1)
    sf.write(path, stereo, 48000)
    x = try_real.load_mono16(path)
    assert x.ndim == 1 and len(x) == SR
    assert abs(float(np.median(x)) - 0.3) < 0.01


def test_parse_enroll_splits_name_and_path():
    assert try_real.parse_enroll(["Celi=data/Celi.wav", "Bo=a=b.wav"]) == {"Celi": "data/Celi.wav", "Bo": "a=b.wav"}


def _fake_models(monkeypatch, calls):
    def fake_separate(mix, n, finetuned=True):
        calls.append((n, finetuned))
        return np.stack([mix * (k + 1) for k in range(n)])

    vecs = {1: np.array([1.0, 0, 0]), 2: np.array([0, 1.0, 0]), 3: np.array([0, 0, 1.0])}

    def fake_embed(x):
        k = int(round(float(np.abs(x).max()) / 0.1))  # stream k (1-based) has peak 0.1 * k
        return vecs[k]

    monkeypatch.setattr(try_real, "separate", fake_separate)
    monkeypatch.setattr(try_real, "embed", fake_embed)


def test_run_writes_labeled_streams_and_report(monkeypatch, tmp_path):
    calls = []
    _fake_models(monkeypatch, calls)
    mix = np.full(SR, 0.1)
    profiles = {"Ana": np.array([0, 1.0, 0]), "Budi": np.array([1.0, 0, 0])}
    report = try_real.run(mix, n_src=3, profiles=profiles, out_dir=tmp_path, finetuned=True)
    assert calls == [(3, True)]
    assert [s["label"] for s in report["streams"]] == ["Budi", "Ana", None]
    assert report["streams"][0]["cosine"] == {"Ana": 0.0, "Budi": 1.0}
    files = sorted(p.name for p in tmp_path.glob("*.wav"))
    assert files == ["stream1_Budi.wav", "stream2_Ana.wav", "stream3_unknown.wav"]
    assert json.loads((tmp_path / "report.json").read_text())["n_src"] == 3


def test_run_without_enrollment_leaves_streams_unlabeled(monkeypatch, tmp_path):
    _fake_models(monkeypatch, [])
    report = try_real.run(np.full(SR, 0.1), n_src=2, profiles={}, out_dir=tmp_path, finetuned=False)
    assert [s["label"] for s in report["streams"]] == [None, None]
    assert sorted(p.name for p in tmp_path.glob("*.wav")) == ["stream1_unknown.wav", "stream2_unknown.wav"]


def test_run_never_writes_clipped_streams(monkeypatch, tmp_path):
    loud = 3.0 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)
    monkeypatch.setattr(try_real, "separate", lambda mix, n, finetuned=True: np.stack([loud, loud / 10]))
    try_real.run(np.full(SR, 0.1), n_src=2, profiles={}, out_dir=tmp_path)
    first, _ = sf.read(tmp_path / "stream1_unknown.wav")
    second, _ = sf.read(tmp_path / "stream2_unknown.wav")
    assert np.abs(first).max() < 1.0 and np.corrcoef(first, loud)[0, 1] > 0.9999
    assert np.abs(second).max() < 1.0 and np.corrcoef(second, loud)[0, 1] > 0.9999


def _tone(peak):
    return peak * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)


def test_playback_level_raises_a_quiet_stream_to_the_loudest_one():
    """Real case: one voice came out 5 dB below the other and was hard to follow."""
    loud, quiet = try_real.playback_level(np.stack([_tone(0.4), _tone(0.2)]))
    assert np.allclose(loud, _tone(0.4)) and np.allclose(quiet, _tone(0.4))


def test_playback_level_limits_the_boost_and_never_clips():
    peaky = _tone(0.1)
    peaky[100] = 0.8
    loud, faint, spiky, silent = try_real.playback_level(np.stack([_tone(0.5), _tone(0.001), peaky, np.zeros(SR)]))
    assert np.abs(faint).max() == pytest.approx(0.001 * try_real.MAX_BOOST, rel=1e-3)  # residue stays faint
    assert np.abs(spiky).max() == pytest.approx(try_real.WAV_PEAK)
    assert not silent.any() and np.allclose(loud, _tone(0.5))


def test_run_labels_the_original_streams_and_writes_the_levelled_ones(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(try_real, "separate", lambda mix, n, finetuned=True: np.stack([_tone(0.4), _tone(0.2)]))
    monkeypatch.setattr(try_real, "embed", lambda x: seen.append(np.abs(x).max()) or np.array([1.0, 0]))
    try_real.run(np.full(SR, 0.1), n_src=2, profiles={}, out_dir=tmp_path)
    second, _ = sf.read(tmp_path / "stream2_unknown.wav")
    assert seen == pytest.approx([0.4, 0.2], rel=1e-3) and np.abs(second).max() == pytest.approx(0.4, abs=1e-3)


def test_run_flags_a_label_that_fits_another_profile_as_well(monkeypatch, tmp_path):
    """Real case: cosine 0.385 to the chosen profile and 0.387 to the other one."""
    _fake_models(monkeypatch, [])
    near = np.array([0.99, np.sqrt(1 - 0.99 ** 2), 0])  # almost the same voice as Budi
    profiles = {"Budi": np.array([1.0, 0, 0]), "Cici": near, "Ana": np.array([0, 0, 1.0])}
    report = try_real.run(np.full(SR, 0.1), n_src=3, profiles=profiles, out_dir=tmp_path)
    first, _, third = report["streams"]
    assert (first["label"], first["confident"]) == ("Budi", False)
    assert first["margin"] == pytest.approx(0.01, abs=1e-3) and first["runner_up"] == "Cici"
    assert (third["label"], third["confident"]) == ("Ana", True)


def test_run_without_a_label_has_no_confidence(monkeypatch, tmp_path):
    _fake_models(monkeypatch, [])
    report = try_real.run(np.full(SR, 0.1), n_src=2, profiles={}, out_dir=tmp_path)
    assert all(s["confident"] is None and s["margin"] is None for s in report["streams"])
