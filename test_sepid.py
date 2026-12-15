"""Checks for SepID Phase 0-2 (data prep, mixing, evaluation)."""
import json

import numpy as np
import pytest
import soundfile as sf

import ceemdan_pre
import evaluate
import make_mix
import nmf_baseline
import prepare_data
from prepare_data import SR_OUT, highpass, normalize_active_level, active_rms_db, to_mono_16k
from make_mix import PEAK_TARGET, mix_at_sir, power_db
from evaluate import oracle_irm, si_snr

RNG = np.random.default_rng(0)


def tone(freq, sr=SR_OUT, dur=2.0):
    t = np.arange(int(sr * dur)) / sr
    return np.sin(2 * np.pi * freq * t)


def test_to_mono_16k_averages_channels_and_resamples():
    stereo = np.stack([tone(440, 48000), tone(440, 48000)], axis=1)
    mono = to_mono_16k(stereo, 48000)
    assert mono.ndim == 1
    assert len(mono) == stereo.shape[0] // 3


def test_highpass_removes_mains_hum_keeps_speech_band():
    hum, voice = tone(50), tone(200)
    att_hum = power_db(highpass(hum)[4000:-4000]) - power_db(hum[4000:-4000])
    att_voice = power_db(highpass(voice)[4000:-4000]) - power_db(voice[4000:-4000])
    assert att_hum < -20
    assert att_voice > -1


def test_normalize_active_level_hits_target_and_ignores_silence():
    speechy = np.concatenate([0.3 * tone(200, dur=1.0), np.zeros(SR_OUT)])
    out = normalize_active_level(speechy, target_db=-26.0)
    assert abs(active_rms_db(out) - (-26.0)) < 0.5


def test_mix_at_sir_reaches_requested_sir_without_clipping():
    target = RNG.standard_normal(SR_OUT * 3)
    interferers = [3 * RNG.standard_normal(SR_OUT * 3) for _ in range(3)]
    for sir in (-5.0, 0.0, 5.0):
        mix, tgt, itf = mix_at_sir(target, interferers, sir)
        assert abs(power_db(tgt) - power_db(itf) - sir) < 0.1
        assert np.allclose(mix, tgt + itf)
        assert np.abs(mix).max() <= PEAK_TARGET + 1e-9


def test_si_snr_is_scale_invariant_and_matches_known_snr():
    ref = RNG.standard_normal(SR_OUT * 2)
    assert si_snr(0.5 * ref, ref) > 100
    noise = RNG.standard_normal(len(ref))
    noise *= np.sqrt(np.sum(ref ** 2) / np.sum(noise ** 2)) / 10 ** (10 / 20)
    assert abs(si_snr(ref + noise, ref) - 10.0) < 0.3


def test_oracle_irm_separates_non_overlapping_tones():
    target, interf = tone(300), tone(3000)
    est = oracle_irm(target + interf, target, interf)
    assert si_snr(est, target) > 20


# ---------- Phase 3: NMF ----------

def test_nmf_kl_recovers_low_rank_nonnegative_matrix():
    V = RNG.random((60, 4)) @ RNG.random((4, 200))
    W, H = nmf_baseline.nmf_kl(V, n_components=4, n_iter=500, seed=0)
    assert (W >= 0).all() and (H >= 0).all()
    assert np.allclose(W.sum(axis=0), 1.0, atol=1e-6)
    assert np.linalg.norm(V - W @ H) / np.linalg.norm(V) < 0.05


def test_nmf_kl_keeps_given_bases_fixed():
    V = RNG.random((30, 50))
    W0 = RNG.random((30, 3))
    W, _ = nmf_baseline.nmf_kl(V, W=W0, n_iter=20)
    assert np.array_equal(W, W0)


def test_supervised_nmf_separates_distinct_voices():
    target_train, interf_train = tone(300) + 0.5 * tone(600), tone(1500) + 0.5 * tone(2500)
    bases = {"t": nmf_baseline.learn_bases(target_train, n_components=4),
             "i": nmf_baseline.learn_bases(interf_train, n_components=4)}
    target, interf = tone(300, dur=1.0), tone(1500, dur=1.0)
    est_t, est_i = nmf_baseline.separate(target + interf, bases["t"], [bases["i"]])
    assert si_snr(est_t, target) > 15
    assert np.allclose(est_t + est_i, target + interf)


def test_separate_applies_mask_hook():
    bases = nmf_baseline.learn_bases(tone(300), n_components=2)
    other = nmf_baseline.learn_bases(tone(1500), n_components=2)
    mix = tone(300, dur=1.0) + tone(1500, dur=1.0)
    seen = {}

    def invert(mask, mix_mag):
        seen["shapes"] = (mask.shape, mix_mag.shape)
        return 1.0 - mask

    est_t, _ = nmf_baseline.separate(mix, bases, [other], mask_fn=invert)
    plain_t, plain_i = nmf_baseline.separate(mix, bases, [other])
    assert seen["shapes"][0] == seen["shapes"][1]
    assert np.allclose(est_t, plain_i, atol=1e-6)


# ---------- edge cases ----------

def test_draw_active_offset_refuses_silent_audio():
    with pytest.raises(SystemExit):
        make_mix.draw_active_offset(np.zeros(SR_OUT * 10), SR_OUT * 5, RNG)


def test_check_target_pitch_needs_target_highest():
    rows = [{"speaker": "Celi", "median_f0_hz": 220.0}, {"speaker": "Celi", "median_f0_hz": 240.0},
            {"speaker": "a", "median_f0_hz": 120.0}]
    assert prepare_data.check_target_pitch(rows)
    assert not prepare_data.check_target_pitch([{"speaker": "Celi", "median_f0_hz": 100.0}, rows[2]])
    assert not prepare_data.check_target_pitch(rows[2:])


@pytest.mark.parametrize("stem, expected", [
    ("Celi", ("Celi", "solo")),
    ("Ceeley audiens sesi 3", ("Celi", "aud3")),
    ("wesli", ("Wesley", "solo")),
    ("Wesley speaker", ("Wesley", "speaker")),
    ("Bentley Speaker", ("Bentley", "speaker")),
    ("william", ("William", "solo")),
    ("m1", ("m1", "solo")),
])
def test_parse_recording_name_maps_aliases_and_sessions(stem, expected):
    assert prepare_data.parse_recording_name(stem) == expected


def test_parse_recording_name_rejects_unknown_pattern():
    with pytest.raises(SystemExit):
        prepare_data.parse_recording_name("Celi rapat kantor")


def test_pick_test_session_prefers_last_audience_session():
    assert make_mix.pick_test_session(["solo", "speaker", "aud1", "aud2"]) == "aud2"
    assert make_mix.pick_test_session(["aud10", "aud9", "solo"]) == "aud10"
    assert make_mix.pick_test_session(["solo", "speaker"]) == "speaker"
    assert make_mix.pick_test_session(["solo"]) is None


def test_split_sessions_holds_out_whole_session():
    sessions = {"solo": np.full(10, 1.0), "speaker": np.full(10, 2.0), "aud1": np.full(10, 3.0)}
    train, test, info = make_mix.split_sessions(sessions)
    assert np.all(test == 3.0)
    assert len(train) == 20 and set(np.unique(train)) == {1.0, 2.0}
    assert info == {"train": ["solo", "speaker"], "test": "aud1", "same_recording": False}


def test_split_sessions_falls_back_to_time_split_for_one_session():
    n = SR_OUT * 20
    train, test, info = make_mix.split_sessions({"solo": np.arange(float(n))})
    assert len(test) == n - int(n * make_mix.TRAIN_FRAC)
    assert test[0] - train[-1] > SR_OUT * 0.9  # ~1 s gap: no utterance straddles train and test
    assert info["test"] == "solo (last 30%)" and info["same_recording"]


def test_split_sessions_refuses_ambiguous_sessions():
    with pytest.raises(ValueError):
        make_mix.split_sessions({"solo": np.ones(10), "other": np.ones(10)})


def test_map_recordings_refuses_two_files_for_one_session(tmp_path):
    files = [tmp_path / "Celi.wav", tmp_path / "Ceeley.wav"]
    with pytest.raises(SystemExit):
        prepare_data.map_recordings(files)
    assert prepare_data.map_recordings(files[:1]) == {files[0]: ("Celi", "solo")}


def test_check_target_pitch_fails_on_unvoiced_recording():
    rows = [{"speaker": "Celi", "median_f0_hz": 220.0}, {"speaker": "a", "median_f0_hz": float("nan")}]
    assert not prepare_data.check_target_pitch(rows)


def test_gate_fails_without_headroom():
    rows = [{"method": "mixture", "sdr": 0.0, "si_snr": 0.0, "sir_db": 0.0},
            {"method": "oracle_irm", "sdr": 5.0, "si_snr": 5.0, "sir_db": 0.0}]
    assert not evaluate.gate(rows)


# ---------- end-to-end on synthetic recordings ----------

def fake_speaker(f0: float, seconds: float, sr: int = 48000, seed: int = 0) -> np.ndarray:
    """Harmonic 'voice' gated on/off like syllables, over a faint noise floor, as stereo."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    voice = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 8))
    gate_on = (np.sin(2 * np.pi * 3 * t) > -0.6).astype(float)  # ~70% "speech"
    x = 0.1 * voice * gate_on + 1e-4 * rng.standard_normal(len(t))
    return np.stack([x, x], axis=1)


@pytest.fixture
def fresh_bases():
    nmf_baseline.trained_bases.cache_clear()
    yield
    nmf_baseline.trained_bases.cache_clear()


def test_pipeline_end_to_end(tmp_path, monkeypatch, fresh_bases):
    raw, clean = tmp_path / "raw", tmp_path / "raw" / "clean_16k"
    train, mixes = tmp_path / "train", tmp_path / "mixtures"
    raw.mkdir()
    for i, (name, f0) in enumerate({"Celi": 220, "m1": 110, "m2": 130, "m3": 150}.items()):
        sf.write(raw / f"{name}.wav", fake_speaker(f0, 14, seed=i), 48000, subtype="PCM_16")
        sf.write(raw / f"{name} audiens sesi 1.wav", fake_speaker(f0, 6, seed=10 + i), 48000, subtype="PCM_16")
    monkeypatch.setattr(prepare_data, "RAW_DIR", raw)
    monkeypatch.setattr(prepare_data, "OUT_DIR", clean)
    monkeypatch.setattr(make_mix, "CLEAN_DIR", clean)
    monkeypatch.setattr(make_mix, "TRAIN_DIR", train)
    monkeypatch.setattr(nmf_baseline, "TRAIN_DIR", train)
    monkeypatch.setattr(ceemdan_pre, "preprocess", ceemdan_pre.centralize)  # real CEEMDAN: minutes per mix
    monkeypatch.setattr(make_mix, "MIX_DIR", mixes)
    monkeypatch.setattr(evaluate, "MIX_DIR", mixes)
    monkeypatch.setattr(evaluate, "RESULTS_CSV", mixes / "results.csv")

    prepare_data.main()
    report = json.loads((clean / "report.json").read_text())
    assert report["target_pitch_ok"]
    assert all(r["active_level_dbfs"] == pytest.approx(-26.0, abs=0.5) for r in report["files"])
    assert (clean / "Celi" / "aud1.wav").exists() and (clean / "m3" / "solo.wav").exists()

    make_mix.main()
    meta = json.loads((mixes / "meta.json").read_text())
    assert meta["split"]["Celi"] == {"train": ["solo"], "test": "aud1", "same_recording": False}
    assert len(meta["mixtures"]) == len(make_mix.SIR_LEVELS_DB) * make_mix.DRAWS_PER_SEGMENT
    assert all(abs(m["measured_sir_db"] - m["sir_db"]) < 0.01 for m in meta["mixtures"])
    assert sorted(p.name for p in train.iterdir()) == ["Celi.wav", "m1.wav", "m2.wav", "m3.wav"]

    with pytest.raises(SystemExit) as exit_info:
        evaluate.main()
    assert exit_info.value.code in (0, 1)
    assert (mixes / "results.csv").exists()


def test_scripts_refuse_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_DIR", tmp_path)
    monkeypatch.setattr(make_mix, "CLEAN_DIR", tmp_path)
    monkeypatch.setattr(evaluate, "MIX_DIR", tmp_path)
    for main in (prepare_data.main, make_mix.main, evaluate.main):
        with pytest.raises(SystemExit):
            main()
