"""Checks for Phase 4 CEEMDAN preprocessing (fast: tiny trials, short signals)."""
import json

import numpy as np
import pytest
import soundfile as sf

import ceemdan_pre
import nmf_baseline
from prepare_data import SR_OUT

RNG = np.random.default_rng(0)


def tone(freq, sr=SR_OUT, dur=2.0):
    t = np.arange(int(sr * dur)) / sr
    return np.sin(2 * np.pi * freq * t)


def short_signal(n=1600):
    return tone(300, dur=n / SR_OUT) + 0.3 * tone(50, dur=n / SR_OUT) + 0.01 * RNG.standard_normal(n)


def synthetic_imfs():
    spikes = np.zeros(2000)
    spikes[::200] = 1.0  # sparse impulses: very high kurtosis
    return np.stack([spikes, np.sin(np.linspace(0, 40 * np.pi, 2000))])  # sinusoid kurtosis 1.5


def test_centralize_gives_zero_mean():
    assert abs(ceemdan_pre.centralize(RNG.random(100) + 5).mean()) < 1e-12


def test_select_keeps_only_high_kurtosis_imfs():
    imfs = synthetic_imfs()
    sig, kurt, kept = ceemdan_pre.select_and_reconstruct(imfs, 3.5)
    assert kept == [0]
    assert np.allclose(sig, imfs[0])
    assert kurt[0] > 3.5 and kurt[1] == pytest.approx(1.5, abs=0.05)


def test_select_falls_back_to_sum_when_none_pass(caplog):
    imfs = synthetic_imfs()[1:]
    with caplog.at_level("WARNING"):
        sig, _, kept = ceemdan_pre.select_and_reconstruct(imfs, 3.5)
    assert kept == []
    assert np.allclose(sig, imfs.sum(axis=0))
    assert "no IMF" in caplog.text


def test_decompose_sums_back_to_input_and_is_reproducible():
    x = short_signal()
    a, b = ceemdan_pre.decompose(x, trials=3), ceemdan_pre.decompose(x, trials=3)
    assert np.allclose(a.sum(axis=0), x)  # PyEMD's returned imfs already include the residue
    assert np.array_equal(a, b)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ceemdan_pre, "CACHE_DIR", tmp_path / "cache")
    return tmp_path / "cache"


def test_preprocess_caches_on_disk(cache, monkeypatch):
    calls = []
    real = ceemdan_pre.decompose
    monkeypatch.setattr(ceemdan_pre, "decompose", lambda x, trials=ceemdan_pre.TRIALS: calls.append(1) or real(x, trials=2))
    x = short_signal()
    first = ceemdan_pre.preprocess(x)
    second = ceemdan_pre.preprocess(x)
    assert len(calls) == 1
    assert first.shape == x.shape and np.array_equal(first, second)
    assert len(list(cache.glob("*.npz"))) == 1
    ceemdan_pre.preprocess(x * 2)  # different content -> different key
    assert len(calls) == 2


def test_cache_key_depends_on_threshold(monkeypatch):
    x = short_signal()
    k1 = ceemdan_pre.cache_key(x)
    monkeypatch.setattr(ceemdan_pre, "KURTOSIS_THRESHOLD", 9.0)
    assert ceemdan_pre.cache_key(x) != k1


def test_ceemdan_nmf_estimates_sum_to_original_mix(monkeypatch):
    bases_t = nmf_baseline.learn_bases(tone(300) + 0.5 * tone(600), n_components=4)
    bases_i = nmf_baseline.learn_bases(tone(1500) + 0.5 * tone(2500), n_components=4)
    monkeypatch.setattr(nmf_baseline, "trained_bases", lambda: (bases_t, (bases_i,)))
    monkeypatch.setattr(ceemdan_pre, "preprocess", lambda m: 0.5 * m)  # differs from mix on purpose
    mix = tone(300, dur=1.0) + tone(1500, dur=1.0)
    est_t, est_i = ceemdan_pre.ceemdan_nmf(mix, mix, mix)
    assert np.allclose(est_t + est_i, mix)


def _write_mixes(root, n):
    for i in range(n):
        d = root / f"mix{i:03d}"
        d.mkdir(parents=True)
        sf.write(d / "mix.wav", short_signal(800) * 0.1, SR_OUT)
    (root / "meta.json").write_text(json.dumps({"mixtures": [{"id": f"mix{i:03d}"} for i in range(n)]}))


def test_precompute_all_writes_summary(tmp_path, cache, monkeypatch):
    mix_dir = tmp_path / "mixtures"
    _write_mixes(mix_dir, 2)
    monkeypatch.setattr(ceemdan_pre, "MIX_DIR", mix_dir)
    monkeypatch.setattr(ceemdan_pre, "process_one", _fake_process_one)
    ceemdan_pre.precompute_all(processes=1)
    summary = json.loads((cache / "summary_mixtures.json").read_text())
    assert set(summary) == {"mix000", "mix001"}
    assert summary["mix000"]["kept"] == [0]


def _fake_process_one(path):
    return path.parent.name, [5.0, 1.5], [0]


def test_precompute_all_missing_meta_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(ceemdan_pre, "MIX_DIR", tmp_path)
    with pytest.raises(SystemExit):
        ceemdan_pre.precompute_all()


def test_process_one_returns_id_kurtosis_kept(tmp_path, cache, monkeypatch):
    monkeypatch.setattr(ceemdan_pre, "decompose", lambda x, trials=2: synthetic_imfs())
    d = tmp_path / "mix000"
    d.mkdir()
    sf.write(d / "mix.wav", RNG.standard_normal(2000) * 0.1, SR_OUT)
    mix_id, kurt, kept = ceemdan_pre.process_one(d / "mix.wav")
    assert mix_id == "mix000" and len(kurt) == 2 and kept == [0]
