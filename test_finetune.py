"""Checks for SepFormer fine-tuning on IndoMix. The smoke test needs the downloaded pretrained model."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from sepid2 import finetune

SR = 8000
RNG = np.random.default_rng(0)


def write_csv(folder: Path, n_mix: int, n_src: int, seconds: float) -> Path:
    rows = []
    t = np.arange(int(SR * seconds)) / SR
    for i in range(n_mix):
        srcs = [0.1 * np.sin(2 * np.pi * (200 + 300 * k + 10 * i) * t) for k in range(n_src)]
        row = {"ID": f"m{i}", "duration": seconds, "mix_wav": str(folder / f"m{i}_mix.wav")}
        sf.write(row["mix_wav"], np.sum(srcs, axis=0), SR, subtype="FLOAT")
        for k, s in enumerate(srcs, 1):
            row[f"s{k}_wav"] = str(folder / f"m{i}_s{k}.wav")
            sf.write(row[f"s{k}_wav"], s, SR, subtype="FLOAT")
        row["genders"] = "FM"[: n_src] if n_src <= 2 else "FMM"
        rows.append(row)
    path = folder / "set.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_dataset_reads_sources_and_crops_training_examples(tmp_path):
    ds = finetune.MixDataset(write_csv(tmp_path, 2, 2, 3.0), crop_s=1.0, seed=0)
    mix, srcs, gender = ds[0]
    assert ds.n_src == 2 and len(ds) == 2
    assert mix.shape == (SR,) and srcs.shape == (SR, 2)
    assert torch.allclose(mix, srcs.sum(-1), atol=1e-5)
    assert gender == "FM"


def test_dataset_crops_change_between_reads(tmp_path):
    ds = finetune.MixDataset(write_csv(tmp_path, 1, 2, 4.0), crop_s=0.5)
    torch.manual_seed(0)
    crops = {float(ds[0][0][0]) for _ in range(8)}
    assert len(crops) > 1


def test_dataset_without_crop_keeps_full_length(tmp_path):
    ds = finetune.MixDataset(write_csv(tmp_path, 1, 3, 2.0), crop_s=None)
    mix, srcs, _ = ds[0]
    assert mix.shape == (2 * SR,) and srcs.shape == (2 * SR, 3)


def test_synthetic_rir_starts_with_direct_path_and_decays():
    rir = finetune.synthetic_rir(np.random.default_rng(0), rt60=0.5)
    assert rir[0] == 1.0 and len(rir) == int(0.5 * SR)
    q = len(rir) // 4
    assert np.sum(rir[1:q] ** 2) > 10 * np.sum(rir[-q:] ** 2)


def test_augmented_dataset_reverberates_sources_and_adds_noise_to_the_mix_only(tmp_path):
    clean = finetune.MixDataset(write_csv(tmp_path, 1, 2, 2.0))
    aug = finetune.MixDataset(tmp_path / "set.csv", augment=True, aug_seed=3)
    mix, srcs, _ = aug[0]
    c_mix, c_srcs, _ = clean[0]
    assert srcs.shape == c_srcs.shape and mix.shape == c_mix.shape
    assert not torch.allclose(srcs, c_srcs, atol=1e-3)  # reverberant targets
    residual = mix - srcs.sum(-1)
    assert 0 < float(residual.pow(2).mean()) < float(mix.pow(2).mean())  # noise present, below the speech
    assert mix.abs().max() <= finetune.AUG_PEAK_LIMIT + 1e-6


def test_augmented_validation_is_deterministic_per_item(tmp_path):
    ds = finetune.MixDataset(write_csv(tmp_path, 2, 2, 1.0), augment=True, aug_seed=5)
    assert torch.equal(ds[1][0], ds[1][0])


def test_augmented_training_draws_new_conditions_each_read(tmp_path):
    ds = finetune.MixDataset(write_csv(tmp_path, 1, 2, 1.0), crop_s=None, augment=True)
    torch.manual_seed(0)
    assert not torch.equal(ds[0][0], ds[0][0])


def test_si_snri_is_zero_for_the_mixture_and_large_for_perfect_estimates():
    t = torch.arange(SR) / SR
    srcs = torch.stack([torch.sin(2 * np.pi * 300 * t), torch.sin(2 * np.pi * 1100 * t)], -1)[None]
    mix = srcs.sum(-1)
    assert finetune.si_snri(srcs.flip(-1), srcs, mix).item() > 50  # permutation-invariant
    assert abs(finetune.si_snri(torch.stack([mix, mix], -1), srcs, mix).item()) < 1e-3


MODEL = Path("pretrained_models/sepformer-wsj02mix")


@pytest.mark.skipif(not (MODEL / "masknet.ckpt").exists(), reason="pretrained SepFormer not downloaded")
def test_finetune_smoke_runs_one_step_and_saves_checkpoint(tmp_path):
    train = write_csv(tmp_path, 2, 2, 1.0)
    out = tmp_path / "run"
    summary = finetune.run(train, train, out, n_src=2, epochs=1, crop_s=0.5, lr=1e-5, batch_size=1,
                           max_steps_per_epoch=1, device="cpu")
    assert (out / "best.ckpt").exists()
    assert {"pretrained_valid_si_snri", "best_valid_si_snri"} <= set(summary)


@pytest.mark.skipif(not (MODEL / "masknet.ckpt").exists(), reason="pretrained SepFormer not downloaded")
def test_finetune_init_ckpt_starts_from_saved_weights(tmp_path):
    train = write_csv(tmp_path, 2, 2, 1.0)
    first = finetune.run(train, train, tmp_path / "a", n_src=2, epochs=0, crop_s=0.5, batch_size=1, device="cpu")
    ckpt = tmp_path / "a" / "best.ckpt"
    state = torch.load(ckpt, weights_only=True)
    key = next(k for k, v in state.items() if v.is_floating_point())
    state[key] = state[key] + 1.0  # make the checkpoint differ from the pretrained weights
    torch.save(state, ckpt)
    resumed = finetune.run(train, train, tmp_path / "b", n_src=2, epochs=0, crop_s=0.5, batch_size=1,
                           device="cpu", init_ckpt=ckpt)
    saved = torch.load(tmp_path / "b" / "best.ckpt", weights_only=True)
    assert torch.equal(saved[key], state[key])
    assert resumed["init_ckpt"] == str(ckpt) and first["init_ckpt"] is None
    assert "init_valid_si_snri" in resumed and "pretrained_valid_si_snri" in first
    with pytest.raises(SystemExit, match="inside out_dir"):
        finetune.run(train, train, tmp_path / "a", n_src=2, epochs=0, device="cpu", init_ckpt=ckpt)


@pytest.mark.skipif(not (MODEL / "masknet.ckpt").exists(), reason="pretrained SepFormer not downloaded")
def test_finetune_augment_flag_reaches_training_and_validation(tmp_path, monkeypatch):
    seen = []
    real = finetune.MixDataset

    def spy(*a, **k):
        seen.append((k.get("augment", False), k.get("aug_seed")))
        return real(*a, **k)

    monkeypatch.setattr(finetune, "MixDataset", spy)
    monkeypatch.setattr("sys.argv", ["finetune", str(write_csv(tmp_path, 2, 2, 1.0)), str(tmp_path / "set.csv"),
                                     str(tmp_path / "run"), "--epochs", "0", "--augment"])
    finetune.main()
    assert seen == [(True, None), (True, finetune.VALID_AUG_SEED)]
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["augment"] is True


def test_augment_room_limits_peak_and_keeps_targets_consistent_with_the_mix(monkeypatch):
    monkeypatch.setattr(finetune, "AUG_NOISE_P", 0.0)
    t = np.arange(SR) / SR
    srcs = np.stack([0.8 * np.sin(2 * np.pi * 300 * t), 0.8 * np.sin(2 * np.pi * 300 * t)], -1)
    mix, out = finetune.augment_room(srcs, np.random.default_rng(1))
    assert np.abs(mix).max() <= finetune.AUG_PEAK_LIMIT + 1e-6
    assert np.allclose(mix, out.sum(-1), atol=1e-5)


def test_synthetic_rir_realises_the_requested_drr():
    rir = finetune.synthetic_rir(np.random.default_rng(2), rt60=0.4, drr_db=6.0)
    assert 10 * np.log10(1.0 / np.sum(rir[1:] ** 2)) == pytest.approx(6.0, abs=1e-6)


def _conv_state(n_src, n=8):
    conv = torch.nn.Conv2d(n, n * n_src, 1)
    return {finetune.SPEAKER_LAYER + ".weight": conv.weight.detach(), finetune.SPEAKER_LAYER + ".bias": conv.bias.detach(),
            "encoder.x": torch.ones(2)}


def test_expand_state_keeps_the_old_speakers_and_adds_a_distinct_one():
    old = _conv_state(3)
    new = finetune.expand_state(old, 4)
    w, w0 = new[finetune.SPEAKER_LAYER + ".weight"], old[finetune.SPEAKER_LAYER + ".weight"]
    assert w.shape == (32, 8, 1, 1) and new[finetune.SPEAKER_LAYER + ".bias"].shape == (32,)
    assert torch.equal(w[:24], w0)
    assert all(not torch.allclose(w[24:], w0[8 * k:8 * (k + 1)]) for k in range(3))
    assert w0.shape == (24, 8, 1, 1)  # the input is not changed


def test_expand_state_leaves_a_matching_checkpoint_alone():
    old = _conv_state(4)
    assert all(torch.equal(v, old[k]) for k, v in finetune.expand_state(old, 4).items())


def test_expand_state_refuses_to_drop_speakers():
    with pytest.raises(ValueError, match="4"):
        finetune.expand_state(_conv_state(4), 3)


@pytest.mark.skipif(not (finetune.MODEL_DIR / "sepformer-wsj03mix").exists(), reason="pretrained model not downloaded")
def test_four_speaker_model_gives_four_streams():
    model = finetune.load_model(4, "cpu")
    with torch.no_grad():
        est = model.separate_batch(0.1 * torch.randn(1, SR))
    assert est.shape == (1, SR, 4) and torch.isfinite(est).all()
