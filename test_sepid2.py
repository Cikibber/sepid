"""Checks for sepid2 (neural separation + enrollment-based speaker selection). Fake models: no downloads."""
import numpy as np
import pytest
import torch

import sepid2.separate as separate_mod
import sepid2.speakers as speakers_mod
from sepid2.pipeline import separate_and_label
from sepid2.separate import separate
from sepid2.speakers import assign, embed, enroll, label_streams

SR = 16000


class FakeSeparator:
    """Mimics SepformerSeparation.separate_batch: (1, T) -> (1, T, n_src). Output k = input * (k + 1)."""

    def __init__(self, n_src: int):
        self.n_src = n_src
        self.calls = 0
        self.input_peaks = []

    def separate_batch(self, mix: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.input_peaks.append(float(mix.abs().max()))
        return torch.stack([mix[0] * (k + 1) for k in range(self.n_src)], dim=-1)[None]


class FakeEncoder:
    """Mimics EncoderClassifier.encode_batch: (1, T) -> (1, 1, 3). Embedding = [mean, std, max]."""

    def encode_batch(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([x.mean(), x.std(), x.abs().max()])[None, None]


@pytest.fixture
def fakes(monkeypatch):
    seps = {n: FakeSeparator(n) for n in (2, 3, 4)}
    seps["requests"] = []  # (n_src, finetuned) of every load_separator call

    def fake_load(n, finetuned):
        seps["requests"].append((n, finetuned))
        return seps[n]

    monkeypatch.setattr(separate_mod, "load_separator", fake_load)
    monkeypatch.setattr(speakers_mod, "load_encoder", lambda: FakeEncoder())
    return seps


class FakeSepformer:
    """Mimics the SepformerSeparation object from_hparams returns: weights live in .mods."""

    def __init__(self):
        self.mods = torch.nn.ModuleDict({"encoder": torch.nn.Linear(2, 2)})
        torch.nn.init.zeros_(self.mods.encoder.weight)


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """Replace the hub download with FakeSepformer and point FINETUNED_CKPT at a known checkpoint (weights = 1)."""
    from speechbrain.inference.separation import SepformerSeparation

    tuned = FakeSepformer()
    torch.nn.init.ones_(tuned.mods.encoder.weight)
    ckpt = tmp_path / "ft.ckpt"
    torch.save(tuned.mods.state_dict(), ckpt)
    monkeypatch.setattr(SepformerSeparation, "from_hparams", lambda *a, **k: FakeSepformer())
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT", ckpt, raising=False)
    monkeypatch.delenv(separate_mod.FINETUNED_CKPT_ENV, raising=False)  # a shell override must not leak in
    monkeypatch.delenv(separate_mod.FINETUNED_CKPT3_ENV, raising=False)
    monkeypatch.delenv(separate_mod.FINETUNED_CKPT4_ENV, raising=False)
    separate_mod._load_separator.cache_clear()
    yield ckpt
    separate_mod._load_separator.cache_clear()


def test_load_separator_finetuned_loads_checkpoint_weights(fake_hub):
    model = separate_mod.load_separator(2, True)
    assert torch.all(model.mods.encoder.weight == 1)


def test_load_separator_pretrained_keeps_hub_weights(fake_hub):
    model = separate_mod.load_separator(2, False)
    assert torch.all(model.mods.encoder.weight == 0)


def test_load_separator_caches_pretrained_and_finetuned_separately(fake_hub):
    assert separate_mod.load_separator(2, True) is not separate_mod.load_separator(2, False)
    assert separate_mod.load_separator(2, True) is separate_mod.load_separator(2, True)


def test_load_separator_shares_one_cache_entry_for_positional_and_keyword_calls(fake_hub):
    assert separate_mod.load_separator(2, finetuned=True) is separate_mod.load_separator(2, True)
    assert separate_mod.load_separator(2) is separate_mod.load_separator(2, False)


def test_load_separator_finetuned_fails_loudly_without_checkpoint(fake_hub, monkeypatch, tmp_path):
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT", tmp_path / "missing.ckpt")
    with pytest.raises(FileNotFoundError):
        separate_mod.load_separator(2, True)


def _fake_ckpt(path, value):
    state = FakeSepformer().mods.state_dict()
    state["encoder.weight"] = torch.full_like(state["encoder.weight"], value)
    torch.save(state, path)
    return path


def test_load_separator_finetuned_three_speakers_loads_its_own_checkpoint(fake_hub, monkeypatch, tmp_path):
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT3", _fake_ckpt(tmp_path / "ft3.ckpt", 3.0))
    assert torch.all(separate_mod.load_separator(3, True).mods.encoder.weight == 3)
    assert torch.all(separate_mod.load_separator(2, True).mods.encoder.weight == 1)


def test_load_separator_env_var_overrides_three_speaker_checkpoint(fake_hub, monkeypatch, tmp_path):
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT3", tmp_path / "missing.ckpt")
    monkeypatch.setenv(separate_mod.FINETUNED_CKPT3_ENV, str(_fake_ckpt(tmp_path / "env3.ckpt", 5.0)))
    assert torch.all(separate_mod.load_separator(3, True).mods.encoder.weight == 5)


def test_load_separator_rejects_finetuned_for_speaker_counts_without_a_model(fake_hub):
    with pytest.raises(ValueError):
        separate_mod.load_separator(5, True)


def test_separate_uses_finetuned_two_speaker_model_by_default(fakes):
    separate(np.ones(SR), 2)
    assert fakes["requests"] == [(2, True)]


def test_separate_pretrained_switch_reaches_every_bisection_pass(fakes):
    separate(np.random.default_rng(7).standard_normal(SR), 4, finetuned=False)
    assert fakes["requests"] == [(2, False)] * 3


def test_separate_three_speakers_uses_finetuned_model_when_requested(fakes):
    separate(np.ones(SR), 3, finetuned=True)
    separate(np.ones(SR), 3, finetuned=False)
    assert fakes["requests"] == [(3, True), (3, False)]


def test_separate_two_speakers_returns_16k_sources_of_input_length(fakes):
    mix = np.random.default_rng(0).standard_normal(SR)
    out = separate(mix, 2)
    assert out.shape == (2, SR)
    assert fakes[2].calls == 1


def test_separate_three_speakers_uses_three_source_model(fakes):
    out = separate(np.ones(SR), 3)
    assert out.shape == (3, SR)
    assert fakes[3].calls == 1 and fakes[2].calls == 0


def test_separate_four_speakers_bisects_with_two_source_model_when_asked(fakes):
    out = separate(np.random.default_rng(1).standard_normal(SR), 4, bisect=True)
    assert out.shape == (4, SR)
    assert fakes[2].calls == 3  # mix -> 2 halves -> each half split again


@pytest.mark.parametrize("n", [1, 5])
def test_separate_rejects_unsupported_speaker_counts(fakes, n):
    with pytest.raises(ValueError):
        separate(np.ones(SR), n)


def test_embed_is_unit_length(fakes):
    e = embed(np.random.default_rng(2).standard_normal(SR))
    assert np.isclose(np.linalg.norm(e), 1.0)


def test_enroll_builds_one_profile_per_speaker(fakes):
    rng = np.random.default_rng(3)
    profiles = enroll({"a": rng.standard_normal(SR), "b": 3 * rng.standard_normal(SR)})
    assert set(profiles) == {"a", "b"}


def test_assign_matches_one_to_one_and_rejects_unknown_voices():
    profiles = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0])}
    streams = np.array([[0, 0.9, 0.1], [0.95, 0.05, 0], [0, 0, 1.0]])
    streams /= np.linalg.norm(streams, axis=1, keepdims=True)
    assert assign(streams, profiles, threshold=0.5) == ["b", "a", None]


def test_assign_never_gives_one_speaker_to_two_streams():
    profiles = {"a": np.array([1.0, 0]), "b": np.array([0, 1.0])}
    streams = np.array([[1.0, 0], [0.9, 0.1]])
    labels = assign(streams / np.linalg.norm(streams, axis=1, keepdims=True), profiles, threshold=0.0)
    assert sorted(labels) == ["a", "b"]


def test_separate_and_label_returns_every_stream_with_its_label(fakes):
    rng = np.random.default_rng(4)
    profiles = enroll({"a": rng.standard_normal(SR), "b": rng.standard_normal(SR)})
    streams = separate_and_label(rng.standard_normal(SR), profiles, n_sources=2, threshold=-1.0)
    assert len(streams) == 2
    assert {label for label, _ in streams} == {"a", "b"}
    assert all(audio.shape == (SR,) for _, audio in streams)


def test_embed_refuses_silent_signal(fakes):
    with pytest.raises(ValueError):
        embed(np.zeros(SR))


def test_separate_feeds_model_peak_normalized_input_and_restores_level(fakes):
    mix = 0.01 * np.sin(2 * np.pi * 200 * np.arange(SR) / SR)  # below 4 kHz: resampling keeps the peak
    out = separate(mix, 2)
    assert fakes[2].input_peaks[0] == pytest.approx(separate_mod.MODEL_PEAK, rel=0.02)
    assert np.abs(out[0]).max() == pytest.approx(np.abs(mix).max(), rel=0.1)  # fake output 0 == input


def test_label_streams_gives_silent_stream_no_label(fakes):
    rng = np.random.default_rng(6)
    profiles = enroll({"a": rng.standard_normal(SR), "b": 5 * rng.standard_normal(SR)})
    labels = label_streams(np.stack([rng.standard_normal(SR), np.zeros(SR)]), profiles, threshold=-1.0)
    assert labels[1] is None and labels[0] in ("a", "b")


def test_load_separator_env_var_overrides_finetuned_checkpoint(fake_hub, monkeypatch, tmp_path):
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT", tmp_path / "missing.ckpt")
    monkeypatch.setenv(separate_mod.FINETUNED_CKPT_ENV, str(fake_hub))
    model = separate_mod.load_separator(2, True)
    assert torch.all(model.mods.encoder.weight == 1)


def test_load_separator_reloads_when_env_checkpoint_changes(fake_hub, monkeypatch, tmp_path):
    other = tmp_path / "other.ckpt"
    state = FakeSepformer().mods.state_dict()
    state["encoder.weight"] = torch.full_like(state["encoder.weight"], 2.0)
    torch.save(state, other)
    monkeypatch.setenv(separate_mod.FINETUNED_CKPT_ENV, str(fake_hub))
    first = separate_mod.load_separator(2, True)
    monkeypatch.setenv(separate_mod.FINETUNED_CKPT_ENV, str(other))
    second = separate_mod.load_separator(2, True)
    assert torch.all(first.mods.encoder.weight == 1) and torch.all(second.mods.encoder.weight == 2)


def test_load_separator_logs_which_checkpoint_it_loaded(fake_hub, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="sepid2.separate"):
        separate_mod.load_separator(2, True)
    assert str(fake_hub.resolve()) in caplog.text and "sha256" in caplog.text


def test_separate_three_speakers_uses_finetuned_model_by_default(fakes):
    separate(np.ones(SR), 3)
    assert fakes["requests"] == [(3, True)]


def test_streams_come_back_at_their_level_in_the_mix(monkeypatch):
    """SepFormer is trained with SI-SNR, so its output gain is arbitrary: unscaled it clips the saved WAVs."""
    t = np.arange(SR) / SR
    a, b = 0.3 * np.sin(2 * np.pi * 440 * t), 0.1 * np.sin(2 * np.pi * 1000 * t)

    class LoudModel:
        def separate_batch(self, mix8):
            est = np.stack([50 * a[::2], -7 * b[::2], 0 * a[::2]], axis=-1)
            return torch.tensor(est, dtype=torch.float32)[None]

    monkeypatch.setattr(separate_mod, "load_separator", lambda n, finetuned: LoudModel())
    out = separate(a + b, 3)
    mid = slice(SR // 4, 3 * SR // 4)  # ignore resampling edges
    assert np.abs(out[0] - a)[mid].max() < 0.01
    assert np.abs(out[1] - b)[mid].max() < 0.01
    assert np.all(out[2] == 0)


def test_runner_up_is_the_best_other_profile_and_its_distance():
    profiles = {"Ana": np.array([1.0, 0.0]), "Budi": np.array([0.8, 0.6]), "Cici": np.array([0.0, -1.0])}
    assert speakers_mod.runner_up(np.array([1.0, 0.0]), profiles, "Ana") == ("Budi", pytest.approx(0.2))
    # one-to-one assignment can force a label that another profile fits better: negative margin
    assert speakers_mod.runner_up(np.array([1.0, 0.0]), profiles, "Budi") == ("Ana", pytest.approx(-0.2))


def test_runner_up_needs_a_label_and_a_second_profile():
    e = np.array([1.0, 0.0])
    assert speakers_mod.runner_up(e, {"Ana": e}, "Ana") == (None, None)
    assert speakers_mod.runner_up(e, {"Ana": e, "Budi": e}, None) == (None, None)


def test_four_speakers_use_the_direct_model_unless_pretrained_or_bisect(monkeypatch):
    calls = []
    monkeypatch.setattr(separate_mod, "_run", lambda x, n, ft: calls.append((n, ft)) or np.zeros((n, len(x))))
    assert separate(np.ones(SR), 4).shape == (4, SR)
    assert calls == [(4, True)]
    calls.clear()
    separate(np.ones(SR), 4, bisect=True)
    assert calls == [(2, True)] * 3
    calls.clear()
    separate(np.ones(SR), 4, finetuned=False)  # the English baseline has no 4-speaker model
    assert calls == [(2, False)] * 3


def test_load_separator_grows_the_three_speaker_model_for_a_four_speaker_checkpoint(fake_hub, monkeypatch, tmp_path):
    from sepid2 import finetune
    monkeypatch.setattr(finetune, "load_model", lambda n, device: FakeSepformer() if n == 4 else None)
    monkeypatch.setattr(separate_mod, "FINETUNED_CKPT4", _fake_ckpt(tmp_path / "ft4.ckpt", 4.0))
    assert torch.all(separate_mod.load_separator(4, True).mods.encoder.weight == 4)
    monkeypatch.setenv(separate_mod.FINETUNED_CKPT4_ENV, str(_fake_ckpt(tmp_path / "env4.ckpt", 6.0)))
    assert torch.all(separate_mod.load_separator(4, True).mods.encoder.weight == 6)
