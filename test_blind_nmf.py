"""Tests for blind_nmf: blind NMF + component grouping, on fast synthetic mixtures."""
import numpy as np
import pytest

import blind_nmf
import ceemdan_pre
import envelope_swap
from prepare_data import SR_OUT

DUR_S = 3.0
GATE_S = 0.25  # on/off gate length


def _speaker(f0: float, seed: int, n: int) -> np.ndarray:
    """Harmonic stack at f0 with its own independent random on/off gating."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR_OUT
    sig = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 12))
    gate_len = int(GATE_S * SR_OUT)
    gates = (rng.random(n // gate_len + 1) > 0.45).astype(float)
    gates[0] = 1.0
    gates[1] = 0.0  # guarantee both on and off states
    gate = np.repeat(gates, gate_len)[:n]
    return sig * gate


@pytest.fixture
def two_speakers() -> tuple[np.ndarray, np.ndarray]:
    n = int(DUR_S * SR_OUT)
    refs = np.stack([_speaker(130.0, 1, n), _speaker(310.0, 2, n)])
    return refs.sum(axis=0), refs


@pytest.fixture(autouse=True)
def fast_settings(monkeypatch):
    monkeypatch.setattr(blind_nmf, "N_COMPONENTS", 8)
    monkeypatch.setattr(blind_nmf, "N_ITER", 60)


def _comodulated_wh(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2 speakers x 3 components; components of a speaker share one gating envelope."""
    F, T = 64, 200
    W = rng.random((F, 6)) + 0.1
    env = []
    for s in range(2):
        gate = np.repeat(rng.random(T // 10) > 0.5, 10).astype(float)
        gate[:10], gate[10:20] = 1.0, 0.0
        env.append(gate)
    H = np.vstack([env[i // 3] * (1 + 0.5 * rng.random()) + 0.02 * rng.random(T) for i in range(6)])
    return W, H, np.array([0, 0, 0, 1, 1, 1])


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))


def test_masks_sum_to_one_and_empty_group_is_zero():
    rng = np.random.default_rng(0)
    W, H = rng.random((16, 4)) + 0.1, rng.random((4, 10)) + 0.1
    labels = np.array([0, 0, 2, 2])  # group 1 empty

    masks = blind_nmf.masks_from_labels(W, H, labels, 3)

    assert masks.shape == (3, 16, 10)
    assert np.all(masks[1] == 0)
    np.testing.assert_allclose(masks.sum(axis=0), 1.0, atol=1e-6)


def test_masks_do_not_mutate_inputs():
    rng = np.random.default_rng(0)
    W, H = rng.random((8, 2)) + 0.1, rng.random((2, 5)) + 0.1
    W0, H0 = W.copy(), H.copy()
    blind_nmf.masks_from_labels(W, H, np.array([0, 1]), 2)
    np.testing.assert_array_equal(W, W0)
    np.testing.assert_array_equal(H, H0)


def test_group_envelope_splits_by_speaker():
    W, H, truth = _comodulated_wh(np.random.default_rng(1))
    labels = blind_nmf.group_envelope(W, H, n_sources=2)
    assert set(labels.tolist()) == {0, 1}
    assert _same_partition(labels, truth)
    np.testing.assert_array_equal(labels, blind_nmf.group_envelope(W, H, n_sources=2))


def test_group_envelope_constant_rows_no_nan():
    W, H, _ = _comodulated_wh(np.random.default_rng(1))
    H = H.copy()
    H[0] = 0.0
    H[1] = 3.0
    labels = blind_nmf.group_envelope(W, H, n_sources=2)
    assert labels.shape == (6,)
    assert labels.min() >= 0 and labels.max() < 2


def test_group_envelope_fewer_clusters_than_requested_still_valid():
    H = np.ones((3, 20))  # all identical constant rows
    labels = blind_nmf.group_envelope(np.ones((4, 3)), H, n_sources=2)
    assert labels.min() >= 0 and labels.max() < 2


def test_group_mfcc_kmeans_valid_and_deterministic():
    rng = np.random.default_rng(3)
    W = rng.random((blind_nmf.N_FFT // 2 + 1, 10)) + 0.01
    H = rng.random((10, 20))
    a = blind_nmf.group_mfcc_kmeans(W, H, n_sources=3)
    b = blind_nmf.group_mfcc_kmeans(W, H, n_sources=3)
    assert a.shape == (10,)
    assert a.min() >= 0 and a.max() < 3
    np.testing.assert_array_equal(a, b)


def test_factorize_shapes_and_reconstruction(two_speakers):
    mix, _ = two_speakers
    mag = np.abs(blind_nmf.stft(mix))
    W, H = blind_nmf.factorize(mag)
    assert W.shape == (mag.shape[0], 8) and H.shape == (8, mag.shape[1])
    assert np.linalg.norm(mag - W @ H) < 0.5 * np.linalg.norm(mag)


def _identity_swap(masks, mix_mag, *args, **kwargs):
    return masks, 0


def _best_corr(est: np.ndarray, ref: np.ndarray) -> float:
    return max(abs(np.corrcoef(e, ref)[0, 1]) for e in est)


def test_separate_blind_envelope_separates_two_speakers(two_speakers, monkeypatch):
    mix, refs = two_speakers
    monkeypatch.setattr(blind_nmf, "N_SOURCES", 2)
    monkeypatch.setattr(envelope_swap, "align_masks_multi", _identity_swap, raising=False)

    est = blind_nmf.separate_blind(mix, "envelope", swap=True, use_ceemdan=False)

    assert est.shape == (2, len(mix))
    assert all(_best_corr(est, r) > 0.7 for r in refs)


def test_separate_blind_mfcc_shape(two_speakers, monkeypatch):
    mix, _ = two_speakers
    monkeypatch.setattr(blind_nmf, "N_SOURCES", 2)
    est = blind_nmf.separate_blind(mix, "mfcc", swap=False, use_ceemdan=False)
    assert est.shape == (2, len(mix))


def test_separate_blind_unknown_grouping_raises(two_speakers):
    with pytest.raises(ValueError):
        blind_nmf.separate_blind(two_speakers[0], "bogus", swap=False, use_ceemdan=False)


def test_ceemdan_and_swap_path_uses_hooks_and_normalizes(two_speakers, monkeypatch):
    mix, _ = two_speakers
    calls = {"pre": 0, "swap": 0}

    def fake_pre(x):
        calls["pre"] += 1
        return x - x.mean()

    def fake_swap(masks, mag, *a, **k):
        calls["swap"] += 1
        return masks, 0

    monkeypatch.setattr(blind_nmf, "N_SOURCES", 2)
    monkeypatch.setattr(ceemdan_pre, "preprocess", fake_pre)
    monkeypatch.setattr(envelope_swap, "align_masks_multi", fake_swap, raising=False)

    est = blind_nmf.separate_blind(mix, "envelope", swap=True, use_ceemdan=True)

    assert calls == {"pre": 1, "swap": 1}
    target = np.linalg.norm(mix) / np.sqrt(2)
    for e in est:
        assert np.linalg.norm(e) <= target * 1.0001  # normalized (peak cap may only reduce)


@pytest.mark.parametrize("name", ["nmf_mfcc", "ceemdan_nmf_mfcc", "nmf_envelope_swap", "sepid_blind"])
def test_method_wrappers_ignore_refs(name, two_speakers, monkeypatch):
    mix, refs = two_speakers
    monkeypatch.setattr(blind_nmf, "N_SOURCES", 2)
    monkeypatch.setattr(ceemdan_pre, "preprocess", lambda x: x - x.mean())
    monkeypatch.setattr(envelope_swap, "align_masks_multi", _identity_swap, raising=False)
    est = getattr(blind_nmf, name)(mix, refs)
    assert est.shape == (2, len(mix))
    assert np.all(np.isfinite(est))
