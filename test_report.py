"""Tests for report.py (Phase 6) using small synthetic results/meta with known numbers."""
import csv
import json

import matplotlib
import numpy as np
import pytest
import soundfile as sf

matplotlib.use("Agg")

import report  # noqa: E402

# 2 segments (start 0 and 5 s) x 2 SIR levels; mixture/nmf_supervised/oracle_irm.
# sdr: mixture = sir level, nmf = mix + 3 (seg 0) or +5 (seg 1), oracle = mix + 10.
SIRS = (-5.0, 0.0)
BOOST = {0.0: 3.0, 5.0: 5.0}


def _make(tmp_path):
    meta, rows = [], []
    for i, (start, sir) in enumerate([(s, l) for s in (0.0, 5.0) for l in SIRS]):
        mid = f"mix{i:03d}"
        meta.append({"id": mid, "sir_db": sir, "target_start_s": start})
        for method, gain in (("mixture", 0.0), ("nmf_supervised", BOOST[start]), ("oracle_irm", 10.0)):
            v = sir + gain
            rows.append({"id": mid, "sir_db": sir, "method": method,
                         "sdr": v, "sir": v + 1, "sar": v + 2, "si_snr": v - 1})
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return csv_path, {"mixtures": meta}, rows


def test_load_results_parses_floats(tmp_path):
    csv_path, _, rows = _make(tmp_path)
    loaded = report.load_results(csv_path)
    assert len(loaded) == len(rows)
    assert loaded[0]["sdr"] == pytest.approx(-5.0)
    assert isinstance(loaded[0]["sir_db"], float) and loaded[0]["id"] == "mix000"


def test_load_results_missing_file_exits(tmp_path):
    with pytest.raises(SystemExit, match="missing"):
        report.load_results(tmp_path / "nope.csv")


def test_summarize_means_and_deltas(tmp_path):
    _, _, rows = _make(tmp_path)
    s = report.summarize(rows)
    nmf = s[("nmf_supervised", -5.0)]
    assert nmf["n"] == 2
    assert nmf["sdr"] == pytest.approx((-1.0, 1.0))
    assert nmf["delta_sdr"] == pytest.approx((4.0, 1.0))  # boosts 3 and 5
    assert nmf["delta_si_snr"] == pytest.approx((4.0, 1.0))
    assert s[("mixture", 0.0)]["delta_sdr"] == pytest.approx((0.0, 0.0))
    assert s[("oracle_irm", 0.0)]["delta_sdr"] == pytest.approx((10.0, 0.0))


def test_method_order_mixture_first_oracle_last():
    rows = [{"method": m, "sir_db": 0.0, "id": "a", "sdr": 0.0, "sir": 0.0, "sar": 0.0, "si_snr": 0.0}
            for m in ("oracle_irm", "zeta", "mixture", "alpha")]
    assert report.method_order(rows) == ["mixture", "zeta", "alpha", "oracle_irm"]


def test_paired_diff_exact_mean_and_ci(tmp_path):
    _, meta, rows = _make(tmp_path)
    mean, lo, hi, n = report.paired_diff(rows, meta, "nmf_supervised", "mixture", "sdr")
    assert mean == pytest.approx(4.0) and n == 2
    assert lo <= mean <= hi
    assert lo >= 3.0 and hi <= 5.0  # segment means are exactly 3 and 5
    # deterministic (seeded)
    assert report.paired_diff(rows, meta, "nmf_supervised", "mixture", "sdr") == (mean, lo, hi, n)


def test_paired_diff_zero_when_identical(tmp_path):
    _, meta, rows = _make(tmp_path)
    assert report.paired_diff(rows, meta, "oracle_irm", "oracle_irm", "sdr") == (0.0, 0.0, 0.0, 2)


def test_paired_diff_no_overlap_exits(tmp_path):
    _, meta, rows = _make(tmp_path)
    with pytest.raises(SystemExit, match="no paired"):
        report.paired_diff(rows, meta, "nmf_supervised", "ghost", "sdr")


def test_compute_comparisons_excludes_bounds_and_flags(tmp_path):
    _, meta, rows = _make(tmp_path)
    rows += [{**r, "method": "new", "sdr": r["sdr"] + 1.0, "si_snr": r["si_snr"] + 1.0}
             for r in rows if r["method"] == "nmf_supervised"]
    comps = report.compute_comparisons(rows, meta)
    assert {c["method"] for c in comps} == {"new"}
    assert {c["metric"] for c in comps} == {"sdr", "si_snr"}
    assert all(c["mean"] == pytest.approx(1.0) and c["lo"] > 0 for c in comps)


def test_write_markdown_contents(tmp_path):
    _, meta, rows = _make(tmp_path)
    rows += [{**r, "method": "new", "sdr": r["sdr"] + 1.0} for r in rows if r["method"] == "nmf_supervised"]
    comps = report.compute_comparisons(rows, meta)
    out = tmp_path / "results.md"
    report.write_markdown(report.summarize(rows), comps, out)
    text = out.read_text(encoding="utf-8")
    for needle in ("| method | SIR_in | n | SDR | SIR | SAR | SI-SNR |", "SDRi", "SI-SNRi",
                   "nmf_supervised", "-2.00 ± 1.00", "CI excludes 0", "lower bound", "upper bound",
                   "not independent"):
        assert needle in text
    assert text.index("| mixture |") < text.index("| oracle_irm |")


def test_write_markdown_no_comparisons(tmp_path):
    _, _, rows = _make(tmp_path)
    out = tmp_path / "r.md"
    report.write_markdown(report.summarize(rows), [], out)
    assert "No methods to compare" in out.read_text(encoding="utf-8")


def test_write_markdown_ci_includes_zero_not_flagged(tmp_path):
    _, _, rows = _make(tmp_path)
    comps = [{"method": "x", "metric": "sdr", "mean": 0.1, "lo": -0.5, "hi": 0.7, "n_segments": 2}]
    out = tmp_path / "r.md"
    report.write_markdown(report.summarize(rows), comps, out)
    assert "CI excludes 0" not in out.read_text(encoding="utf-8").split("Comparison")[1].split("Note")[0]


def test_plot_creates_png(tmp_path):
    _, _, rows = _make(tmp_path)
    out = tmp_path / "sdr.png"
    report.plot(report.summarize(rows), out)
    assert out.exists() and out.stat().st_size > 1000


def _write_clip(d, name, x):
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / f"{name}.wav", x, 16000, subtype="FLOAT")


def test_export_listening(tmp_path, monkeypatch):
    mix_dir = tmp_path / "mixtures"
    monkeypatch.setattr(report, "MIX_DIR", mix_dir)
    rng = np.random.default_rng(0)
    ids = ["mix000", "mix001"]
    for i in ids:
        _write_clip(mix_dir / i, "mix", rng.standard_normal(800))
        _write_clip(mix_dir / i, "target", rng.standard_normal(800))
        _write_clip(mix_dir / i, "interference", rng.standard_normal(800))
    sirs = {"mix000": -5.0, "mix001": 0.0}
    methods = {"a": lambda m, t, i: (0.5 * m, 0.5 * m), "b": lambda m, t, i: (3.0 * m, m)}
    out = tmp_path / "listen"
    report.export_listening(methods, ids, out_dir=out, sir_by_id=sirs)

    for i in ids:
        for name in ("mix", "target", "a", "b"):
            assert (out / i / f"{name}.wav").exists()
        for name in ("a", "b"):
            x, _ = sf.read(out / i / f"{name}.wav")
            assert np.abs(x).max() <= 0.9 + 1e-6
    with (out / "mos_sheet.csv").open(newline="") as fh:
        sheet = list(csv.DictReader(fh))
    with (out / "answer_key.csv").open(newline="") as fh:
        key = list(csv.DictReader(fh))
    assert list(sheet[0]) == ["listener", "mixture_id", "sir_db", "method", "clip_file", "mos_1to5", "comments"]
    assert len(sheet) == 4 and len(key) == 4
    assert all(r["method"] in ("A", "B") for r in sheet)  # blind labels only
    mapped = {(k["mixture_id"], k["blind_label"]): k["method"] for k in key}
    assert set(mapped.values()) == {"a", "b"}
    for r in sheet:
        assert (out / r["clip_file"]).exists()
        assert (r["mixture_id"], r["method"]) in mapped
    # blind clip files live under blind/ and do not carry method names
    assert all(r["clip_file"].startswith("blind/") for r in sheet)


def test_main_end_to_end(tmp_path, monkeypatch):
    csv_path, meta, _ = _make(tmp_path)
    monkeypatch.setattr(report, "RESULTS_CSV", csv_path)
    monkeypatch.setattr(report, "META_JSON", tmp_path / "meta.json")
    monkeypatch.setattr(report, "RESULTS_MD", tmp_path / "results.md")
    monkeypatch.setattr(report, "PLOT_PNG", tmp_path / "p.png")
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    report.main([])
    assert (tmp_path / "results.md").exists() and (tmp_path / "p.png").exists()


def test_main_missing_meta_exits(tmp_path, monkeypatch):
    csv_path, _, _ = _make(tmp_path)
    monkeypatch.setattr(report, "RESULTS_CSV", csv_path)
    monkeypatch.setattr(report, "META_JSON", tmp_path / "absent.json")
    with pytest.raises(SystemExit, match="missing"):
        report.main([])


def test_main_listening_flag(tmp_path, monkeypatch):
    csv_path, meta, _ = _make(tmp_path)
    for name, val in (("RESULTS_CSV", csv_path), ("META_JSON", tmp_path / "meta.json"),
                      ("RESULTS_MD", tmp_path / "r.md"), ("PLOT_PNG", tmp_path / "p.png"),
                      ("MIX_DIR", tmp_path / "mixtures"), ("LISTEN_DIR", tmp_path / "listen")):
        monkeypatch.setattr(report, name, val)
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    for m in meta["mixtures"]:
        for n in ("mix", "target", "interference"):
            _write_clip(tmp_path / "mixtures" / m["id"], n, np.ones(100) * 0.2)
    monkeypatch.setattr(report, "listening_methods",
                        lambda: {"a": lambda m, t, i: (0.5 * m, 0.5 * m)})
    report.main(["--listening"])
    # first id of each SIR level: mix000 (-5) and mix001 (0)
    assert (tmp_path / "listen" / "mix000" / "a.wav").exists()
    assert (tmp_path / "listen" / "mix001" / "a.wav").exists()
    assert not (tmp_path / "listen" / "mix002").exists()
    assert (tmp_path / "listen" / "answer_key.csv").exists()


def test_first_id_per_sir(tmp_path):
    _, meta, _ = _make(tmp_path)
    assert report.first_id_per_sir(meta) == ["mix000", "mix001"]
