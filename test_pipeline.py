"""Checks for the Phase 5 SepID full pipeline wiring."""
import numpy as np

import ceemdan_pre
import nmf_baseline
import sepid_pipeline
from prepare_data import SR_OUT


def tone(freq: float, dur: float = 1.0) -> np.ndarray:
    t = np.arange(int(SR_OUT * dur)) / SR_OUT
    return np.sin(2 * np.pi * freq * t)


def fake_bases(monkeypatch):
    t_b = nmf_baseline.learn_bases(tone(300, 2.0) + 0.5 * tone(600, 2.0), n_components=4)
    i_b = nmf_baseline.learn_bases(tone(1500, 2.0) + 0.5 * tone(2500, 2.0), n_components=4)
    monkeypatch.setattr(nmf_baseline, "trained_bases", lambda: (t_b, (i_b,)))


def test_l2_normalize_matches_reference_energy():
    ref = 0.5 * tone(300)
    out = sepid_pipeline.l2_normalize(0.01 * tone(300), reference=ref)
    assert np.isclose(np.linalg.norm(out), np.linalg.norm(ref), rtol=1e-6)


def test_l2_normalize_never_clips_and_handles_silence():
    loud = sepid_pipeline.l2_normalize(0.01 * tone(300), reference=50 * tone(300))
    assert np.abs(loud).max() <= sepid_pipeline.PEAK_LIMIT + 1e-9
    assert np.array_equal(sepid_pipeline.l2_normalize(np.zeros(10), tone(300)[:10]), np.zeros(10))


def test_nmf_swap_estimates_sum_to_mix(monkeypatch):
    fake_bases(monkeypatch)
    mix = tone(300) + tone(1500)
    est_t, est_i = sepid_pipeline.nmf_swap(mix, None, None)
    assert np.allclose(est_t + est_i, mix)


def test_full_pipeline_runs_ceemdan_once_and_finds_target(monkeypatch):
    fake_bases(monkeypatch)
    calls = []

    def fake_pre(x):
        calls.append(len(x))
        return x - x.mean()

    monkeypatch.setattr(ceemdan_pre, "preprocess", fake_pre)
    target, interf = tone(300), tone(1500)
    mix = target + interf
    est_t, est_i = sepid_pipeline.sepid_full(mix, target, interf)
    assert calls == [len(mix)]
    assert np.abs(est_t).max() <= sepid_pipeline.PEAK_LIMIT + 1e-9
    assert np.corrcoef(est_t, target)[0, 1] > 0.9
    assert len(est_i) == len(mix)
