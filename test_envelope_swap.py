"""Tests for envelope_swap: synthetic co-modulated sources, one envelope per source."""
import numpy as np
import pytest

from envelope_swap import (MAX_PASSES, align_mask, align_masks_multi, apply_swaps, envelopes,
                           find_swaps, reference_envelopes)

F, T = 40, 300


def _smooth_env(rng: np.random.Generator, width: int = 9) -> np.ndarray:
    noise = rng.random(T + width) ** 2
    return np.convolve(noise, np.ones(width) / width, mode="valid")[:T] + 0.05


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    gain_a = rng.uniform(0.5, 1.5, (F, 1))
    gain_b = rng.uniform(0.5, 1.5, (F, 1))
    a = gain_a * _smooth_env(rng)[None, :]
    b = gain_b * _smooth_env(rng)[None, :]
    mix = a + b
    return a / mix, mix  # correct target soft mask (time-varying), mixture magnitude


def _flip(mask, bins):
    out = mask.copy()
    out[list(bins)] = 1.0 - out[list(bins)]
    return out


def test_correct_mask_has_no_swaps(scene):
    mask, mix = scene
    aligned, swaps = align_mask(mask, mix)
    assert not swaps.any()
    np.testing.assert_allclose(aligned, mask)


@pytest.mark.parametrize("bins", [(5, 17, 30), (0,), (F - 1,), (0, F - 1, 20)])
def test_flipped_bins_detected_and_restored(scene, bins):
    mask, mix = scene
    aligned, swaps = align_mask(_flip(mask, bins), mix)
    assert set(np.flatnonzero(swaps)) == set(bins)
    np.testing.assert_allclose(aligned, mask)


def test_find_swaps_marks_only_flipped_bins(scene):
    mask, mix = scene
    flipped = _flip(mask, (10, 25))
    swaps = find_swaps(flipped * mix, (1 - flipped) * mix)
    assert set(np.flatnonzero(swaps)) == {10, 25}


def test_min_gain_blocks_swaps(scene):
    mask, mix = scene
    flipped = _flip(mask, (10,))
    swaps = find_swaps(flipped * mix, (1 - flipped) * mix, min_gain=100.0)
    assert not swaps.any()


def test_apply_swaps_is_pure_and_bounded():
    mask = np.array([[0.2, 0.9], [0.5, 0.0], [1.0, 0.3]])
    before = mask.copy()
    swaps = np.array([True, False, True])
    out = apply_swaps(mask, swaps)
    np.testing.assert_array_equal(mask, before)
    np.testing.assert_allclose(out, [[0.8, 0.1], [0.5, 0.0], [0.0, 0.7]])
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_zero_energy_bins_no_nan_no_swap(scene):
    mask, mix = scene
    mix = mix.copy()
    mask = mask.copy()
    mix[[3, 20]] = 0.0
    mask[[3, 20]] = 0.0
    aligned, swaps = align_mask(mask, mix)
    assert np.isfinite(aligned).all()
    assert not swaps[[3, 20]].any()
    assert np.isfinite(envelopes(mix)).all()


def test_envelopes_are_zscored_and_constant_rows_zero():
    mag = np.vstack([np.arange(10.0), np.full(10, 3.0)])
    env = envelopes(mag)
    assert env[0].mean() == pytest.approx(0.0, abs=1e-9)
    assert env[0].std() == pytest.approx(1.0)
    assert not env[1].any()


def test_reference_envelopes_exclude_self_and_handle_edges():
    env = np.arange(5.0)[:, None] * np.ones((5, 2))
    ref = reference_envelopes(env, neighbors=1)
    np.testing.assert_allclose(ref[:, 0], [1.0, 1.0, 2.0, 3.0, 3.0])
    ref3 = reference_envelopes(env, neighbors=10)  # window larger than F
    assert ref3[0, 0] == pytest.approx(np.mean([1, 2, 3, 4]))


def test_single_bin_input_has_no_swaps():
    mag = np.ones((1, 8))
    assert not find_swaps(mag, mag).any()


def test_max_passes_is_bounded():
    assert MAX_PASSES == 3


# ---- N-source version ----

def _multi_scene(n_src: int, overlap: float = 0.2):
    """Each source owns a band with its own co-modulated envelope; others leak at `overlap`."""
    rng = np.random.default_rng(1)
    owner = np.arange(F) * n_src // F
    weight = np.where(owner[None, :] == np.arange(n_src)[:, None], 1.0, overlap)  # (N, F)
    gain = rng.uniform(0.5, 1.5, (n_src, F))
    envs = np.stack([_smooth_env(rng) for _ in range(n_src)])  # (N, T)
    mags = weight[:, :, None] * gain[:, :, None] * envs[:, None, :]
    mix = mags.sum(axis=0)
    return mags / mix, mix


def _cycle(masks, bins):
    out = masks.copy()
    out[:, list(bins)] = np.roll(masks[:, list(bins)], 1, axis=0)
    return out


@pytest.mark.parametrize("n_src", [3, 4])
def test_multi_restores_cyclic_corruption(n_src):
    masks, mix = _multi_scene(n_src)
    bins = (7, 20, 33)
    aligned, n_swapped = align_masks_multi(_cycle(masks, bins), mix)
    np.testing.assert_allclose(aligned, masks)
    assert n_swapped == len(bins)


@pytest.mark.parametrize("n_src", [3, 4])
def test_multi_correct_masks_unchanged(n_src):
    masks, mix = _multi_scene(n_src)
    aligned, n_swapped = align_masks_multi(masks, mix)
    assert n_swapped == 0
    np.testing.assert_array_equal(aligned, masks)


def test_multi_zero_energy_bin_no_nan_unchanged():
    masks, mix = _multi_scene(4)
    mix = mix.copy()
    masks = masks.copy()
    mix[:, 12] = 0.0
    masks[:, 12] = 0.25
    aligned, n_swapped = align_masks_multi(masks, mix)
    assert np.isfinite(aligned).all()
    np.testing.assert_array_equal(aligned[:, 12], masks[:, 12])
    assert n_swapped == 0


def test_multi_rejects_more_than_five_sources():
    with pytest.raises(ValueError):
        align_masks_multi(np.full((6, 10, 20), 1 / 6), np.ones((10, 20)))


def test_multi_does_not_mutate_inputs():
    masks, mix = _multi_scene(4)
    corrupted = _cycle(masks, (7, 20))
    before_m, before_x = corrupted.copy(), mix.copy()
    align_masks_multi(corrupted, mix)
    np.testing.assert_array_equal(corrupted, before_m)
    np.testing.assert_array_equal(mix, before_x)


def test_multi_min_gain_blocks_swaps():
    masks, mix = _multi_scene(3)
    aligned, n_swapped = align_masks_multi(_cycle(masks, (7,)), mix, min_gain=100.0)
    assert n_swapped == 0


def test_multi_two_sources_agrees_with_align_mask(scene):
    mask, mix = scene
    corrupted = _flip(mask, (5, 17, 30))
    ref, swaps = align_mask(corrupted, mix)
    out, n_swapped = align_masks_multi(np.stack([corrupted, 1.0 - corrupted]), mix)
    np.testing.assert_allclose(out[0], ref)
    assert n_swapped == int(swaps.sum())


def test_multi_runtime_realistic_size():
    import time
    rng = np.random.default_rng(2)
    masks = rng.dirichlet(np.ones(4), size=(513, 313)).transpose(2, 0, 1)
    mix = rng.random((513, 313))
    start = time.perf_counter()
    align_masks_multi(masks, mix)
    assert time.perf_counter() - start < 2.0
