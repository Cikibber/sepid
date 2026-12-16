"""Checks for the 4-speaker 'cocktail party' mixing and evaluation (Option B)."""
import json

import numpy as np
import pytest
import soundfile as sf

import evaluate_party
import evaluate_party2
import sepid2.speakers
import make_mix_party
from prepare_data import SR_OUT

RNG = np.random.default_rng(1)


def test_mix_equal_gives_every_source_the_same_power_without_clipping():
    sources = [RNG.standard_normal(SR_OUT) * g for g in (0.1, 1.0, 3.0, 0.5)]
    mix, scaled = make_mix_party.mix_equal(sources)
    powers = [np.mean(s ** 2) for s in scaled]
    assert np.allclose(powers, powers[0], rtol=1e-6)
    assert np.allclose(mix, np.sum(scaled, axis=0))
    assert np.abs(mix).max() <= make_mix_party.PEAK_TARGET + 1e-9


def test_oracle_masks_recover_separate_tones():
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) for f in (200, 700, 1500, 3000)])
    ests = evaluate_party.oracle_irm_multi(refs.sum(0), refs)
    assert ests.shape == refs.shape
    for e, r in zip(ests, refs):
        assert np.corrcoef(e, r)[0, 1] > 0.99


def test_score_matches_estimates_to_speakers_by_best_permutation():
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * m * t))
                     for f, m in ((200, 3), (700, 5), (1500, 7))])
    shuffled = refs[[2, 0, 1]] + 0.01 * RNG.standard_normal(refs.shape)
    rows = evaluate_party.score(shuffled, refs, ["a", "b", "c"])
    assert [r["speaker"] for r in rows] == ["a", "b", "c"]
    assert all(r["sdr"] > 20 and r["si_snr"] > 20 for r in rows)


def test_party_end_to_end(tmp_path, monkeypatch):
    clean = tmp_path / "clean"
    clean.mkdir()
    t = np.arange(SR_OUT * 40) / SR_OUT
    for i, (name, f0) in enumerate({"Celi": 220, "m1": 110, "m2": 140, "m3": 170}.items()):
        gate = (np.sin(2 * np.pi * (2 + i) * t) > -0.5).astype(float)
        x = 0.1 * sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 6)) * gate
        (clean / name).mkdir()
        sf.write(clean / name / "solo.wav", x + 1e-4 * RNG.standard_normal(len(t)), SR_OUT, subtype="FLOAT")
    party = tmp_path / "party"
    monkeypatch.setattr(make_mix_party, "CLEAN_DIR", clean)
    monkeypatch.setattr(make_mix_party, "PARTY_DIR", party)
    monkeypatch.setattr(make_mix_party, "N_MIX", 2)
    make_mix_party.main()
    meta = json.loads((party / "meta.json").read_text())
    assert meta["speakers"] == ["Celi", "m1", "m2", "m3"]
    assert len(meta["mixtures"]) == 2
    assert {p.name for p in (party / "mix000").iterdir()} == {"mix.wav", "s_Celi.wav", "s_m1.wav", "s_m2.wav", "s_m3.wav"}

    monkeypatch.setattr(evaluate_party, "PARTY_DIR", party)
    monkeypatch.setattr(evaluate_party, "RESULTS_CSV", party / "results.csv")
    monkeypatch.setattr(evaluate_party, "LISTEN_DIR", tmp_path / "listen")
    monkeypatch.setattr(evaluate_party, "PROCESSES", 1)
    monkeypatch.setattr(evaluate_party, "RESULTS_MD", party / "results.md")
    monkeypatch.setattr(evaluate_party, "METHODS", {
        "mixture": evaluate_party.mixture_bound, "oracle_irm": evaluate_party.oracle_bound})
    evaluate_party.main(listen_ids=["mix000"])
    assert (party / "results.csv").exists()
    assert (tmp_path / "listen" / "mix000" / "oracle_irm" / "Celi.wav").exists()


def test_main_refuses_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(make_mix_party, "CLEAN_DIR", tmp_path)
    monkeypatch.setattr(evaluate_party, "PARTY_DIR", tmp_path)
    with pytest.raises(SystemExit):
        make_mix_party.main()
    with pytest.raises(SystemExit):
        evaluate_party.main()


def test_order_by_profile_puts_each_stream_at_its_speaker_and_zeros_the_missing_one(monkeypatch):
    profiles = {"a": np.array([1.0, 0, 0]), "b": np.array([0, 1.0, 0]), "c": np.array([0, 0, 1.0])}
    fake_emb = {1.0: np.array([0, 1.0, 0]), 2.0: np.array([1.0, 0, 0])}  # stream value -> embedding
    monkeypatch.setattr(sepid2.speakers, "embed", lambda x: fake_emb[float(x[0])])
    streams = np.stack([np.full(10, 1.0), np.full(10, 2.0)])
    out = evaluate_party.order_by_profile(streams, profiles, ["a", "b", "c"])
    assert out.shape == (3, 10)
    assert np.all(out[0] == 2.0) and np.all(out[1] == 1.0) and not out[2].any()


@pytest.mark.parametrize("method, finetuned", [("sepformer_bisect", False), ("sepformer_bisect_ft", True)])
def test_bisect_methods_compare_pretrained_baseline_with_finetuned(monkeypatch, method, finetuned):
    calls = []
    monkeypatch.setattr(evaluate_party, "_party_speakers", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(evaluate_party, "speaker_profiles", lambda s: {})
    monkeypatch.setattr(evaluate_party, "order_by_profile", lambda streams, profiles, speakers: streams)
    monkeypatch.setattr(evaluate_party, "separate",
                        lambda mix, n, finetuned, bisect: calls.append((n, finetuned, bisect)) or np.zeros((n, len(mix))))
    out = evaluate_party.METHODS[method](np.ones(8), np.zeros((4, 8)))
    assert calls == [(4, finetuned, True)] and out.shape == (4, 8)
    assert method in evaluate_party.LABELED_METHODS


def test_evaluate_pair_scores_pretrained_and_finetuned_two_speaker_separation(monkeypatch):
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) * (1 + 0.5 * np.sin(2 * np.pi * m * t)) for f, m in ((200, 3), (900, 5))])
    calls = []
    monkeypatch.setattr(evaluate_party2, "separate", lambda mix, n, finetuned: calls.append((n, finetuned))
                        or refs[::-1] + 1e-3 * RNG.standard_normal(refs.shape))
    monkeypatch.setattr(evaluate_party2, "order_by_profile", lambda streams, profiles, speakers: streams[::-1])
    rows = evaluate_party2.evaluate_pair("mix000_a_b", refs, ["a", "b"], profiles={})
    assert sorted(calls) == [(2, False), (2, True)]
    assert {(r["method"], r["speaker"]) for r in rows} == {
        (m, s) for m in ("sepformer2", "sepformer2_ft") for s in ("a", "b")}
    assert all(r["label_ok"] and r["si_snri"] > 20 and r["sdri"] > 20 for r in rows)


def test_summarize_pairs_reports_both_variants_with_selection_and_paired_gain():
    rows = [{"id": i, "method": m, "speaker": s, "si_snri": v, "sdri": v, "si_snr": v, "sdr": v,
             "label_ok": True, "owner_si_snr": v}
            for i in ("p0", "p1") for s in ("a", "b") for m, v in (("sepformer2", 1.0), ("sepformer2_ft", 3.0))]
    text = "\n".join(evaluate_party2.summarize_pairs(rows))
    assert "sepformer2_ft" in text and "4/4 = 100%" in text and "+2.00 dB" in text


def test_label_truth_owns_each_estimate_by_si_snr_not_by_label():
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) for f in (200, 900, 2100)])
    ests = np.stack([refs[1], np.zeros(SR_OUT), refs[0] + 0.01 * RNG.standard_normal(SR_OUT)])
    owner, quality = evaluate_party.label_truth(ests, refs)
    assert owner == [1, None, 0]
    assert quality[0] > 20 and quality[1] is None


def test_selection_accuracy_counts_label_hits_and_skips_unscorable_rows():
    rows = [{"method": "m", "label_ok": True, "owner_si_snr": 5.0},
            {"method": "m", "label_ok": False, "owner_si_snr": -8.0},
            {"method": "m", "label_ok": None, "owner_si_snr": None},
            {"method": "other", "label_ok": True, "owner_si_snr": 9.0}]
    assert evaluate_party.selection_accuracy(rows, "m") == (1, 2)
    assert evaluate_party.selection_accuracy(rows, "m", min_si_snr=0.0) == (1, 1)


def test_score_flags_silent_estimates():
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) for f in (200, 900)])
    rows = evaluate_party.score(np.stack([refs[0], np.zeros(SR_OUT)]), refs, ["a", "b"])
    assert [r["est_silent"] for r in rows] == [False, True]


def test_evaluate_pair_scores_three_speaker_subsets_with_the_three_source_model(monkeypatch):
    t = np.arange(SR_OUT) / SR_OUT
    refs = np.stack([np.sin(2 * np.pi * f * t) for f in (300, 1100, 2300)])
    calls = []
    monkeypatch.setattr(evaluate_party2, "separate", lambda mix, n, finetuned: calls.append((n, finetuned))
                        or refs[::-1] + 1e-3 * RNG.standard_normal(refs.shape))
    monkeypatch.setattr(evaluate_party2, "order_by_profile", lambda streams, profiles, speakers: streams[::-1])
    rows = evaluate_party2.evaluate_pair("mix000_a_b_c", refs, ["a", "b", "c"], profiles={})
    assert sorted(calls) == [(3, False), (3, True)]
    assert {(r["method"], r["speaker"]) for r in rows} == {
        (m, s) for m in ("sepformer3", "sepformer3_ft") for s in ("a", "b", "c")}
    assert all(r["label_ok"] and r["si_snri"] > 20 for r in rows)


def test_summarize_pairs_names_the_variants_for_three_speakers():
    rows = [{"id": i, "method": m, "speaker": s, "si_snri": v, "sdri": v, "si_snr": v, "sdr": v,
             "label_ok": True, "owner_si_snr": v}
            for i in ("t0", "t1") for s in "abc" for m, v in (("sepformer3", 1.0), ("sepformer3_ft", 4.0))]
    text = "\n".join(evaluate_party2.summarize_pairs(rows, 3))
    assert "sepformer3_ft" in text and "6/6 = 100%" in text and "+3.00 dB" in text


def test_sepformer3_method_stays_the_pretrained_baseline(monkeypatch):
    calls = []
    monkeypatch.setattr(evaluate_party, "_party_speakers", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(evaluate_party, "speaker_profiles", lambda s: {})
    monkeypatch.setattr(evaluate_party, "order_by_profile", lambda streams, profiles, speakers: streams)
    monkeypatch.setattr(evaluate_party, "separate",
                        lambda mix, n, finetuned=True: calls.append((n, finetuned)) or np.zeros((n, len(mix))))
    evaluate_party.METHODS["sepformer3"](np.ones(8), np.zeros((4, 8)))
    assert calls == [(3, False)]
