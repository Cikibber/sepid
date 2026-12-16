"""Tests for the local testing app's core logic (no browser, fake models)."""
import json

import numpy as np
import pytest
import soundfile as sf

import app

SR = 16000


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    enroll, sessions, team = tmp_path / "enroll", tmp_path / "sessions", tmp_path / "team"
    monkeypatch.setattr(app, "ENROLL_DIR", enroll)
    monkeypatch.setattr(app, "SESSIONS_DIR", sessions)
    monkeypatch.setattr(app, "TEAM_DIR", team)
    return enroll, sessions, team


def _wav(path, seconds=1.0, sr=SR, value=0.1):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.full(int(seconds * sr), value), sr)
    return path


@pytest.mark.parametrize("raw, expected", [("  Ibu Ani ", "Ibu_Ani"), ("Celi", "Celi"), ("a/b..c", "abc")])
def test_safe_name_keeps_only_filename_safe_characters(raw, expected):
    assert app.safe_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "../.."])
def test_safe_name_rejects_empty_names(raw):
    with pytest.raises(ValueError):
        app.safe_name(raw)


def test_save_enrollment_writes_mono_16k_wav(dirs, tmp_path):
    src = tmp_path / "rec.wav"
    sf.write(src, np.zeros((4 * 48000, 2)) + 0.2, 48000)
    out = app.save_enrollment(" Budi ", str(src))
    assert out == dirs[0] / "Budi.wav"
    x, sr = sf.read(out)
    assert sr == SR and x.ndim == 1 and len(x) == 4 * SR


def test_save_enrollment_rejects_too_short_recordings(dirs, tmp_path):
    with pytest.raises(ValueError):
        app.save_enrollment("Budi", str(_wav(tmp_path / "short.wav", seconds=1.0)))


def test_list_profiles_merges_own_and_optional_team_recordings(dirs):
    enroll, _, team = dirs
    _wav(enroll / "Budi.wav")
    _wav(team / "Celi" / "solo.wav")
    assert app.list_profiles(include_team=False) == {"Budi": enroll / "Budi.wav"}
    assert app.list_profiles(include_team=True) == {"Budi": enroll / "Budi.wav", "Celi": team / "Celi" / "solo.wav"}


def test_process_saves_session_and_runs_selected_profiles(dirs, tmp_path, monkeypatch):
    enroll, sessions, _ = dirs
    _wav(enroll / "Budi.wav")
    _wav(enroll / "Ana.wav")
    seen = {}

    def fake_run(mix, n_src, profiles, out_dir, finetuned=True):
        seen.update(n=n_src, names=sorted(profiles), finetuned=finetuned, out=out_dir, length=len(mix))
        return {"streams": [{"file": "stream1_Budi.wav", "label": "Budi", "cosine": {}}]}

    monkeypatch.setattr(app, "run", fake_run)
    monkeypatch.setattr(app, "embed", lambda x: np.ones(3) / np.sqrt(3))
    report, session = app.process(str(_wav(tmp_path / "mix.wav", seconds=2.0)), 3, True, ["Budi"], False)
    assert seen == {"n": 3, "names": ["Budi"], "finetuned": True, "out": session, "length": 2 * SR}
    assert session.parent == sessions and (session / "mix.wav").exists()
    assert report["streams"][0]["label"] == "Budi"


def test_process_rejects_recordings_longer_than_the_memory_limit(dirs, tmp_path):
    with pytest.raises(ValueError):
        app.process(str(_wav(tmp_path / "long.wav", seconds=app.MAX_MIX_S + 1)), 2, True, [], False)


def test_save_feedback_writes_truth_and_note(tmp_path):
    app.save_feedback(tmp_path, ["Budi", "unknown"], "stream 2 masih campur")
    assert json.loads((tmp_path / "feedback.json").read_text(encoding="utf-8")) == {
        "truth": ["Budi", "unknown"], "note": "stream 2 masih campur"}


def test_safe_name_caps_length():
    assert app.safe_name("a" * 100) == "a" * app.MAX_NAME_LEN


def test_save_enrollment_rejects_too_long_recordings(dirs, tmp_path):
    with pytest.raises(ValueError):
        app.save_enrollment("Budi", str(_wav(tmp_path / "long.wav", seconds=app.MAX_ENROLL_S + 1)))


def test_save_enrollment_refuses_to_overwrite_unless_asked(dirs, tmp_path):
    src = str(_wav(tmp_path / "rec.wav", seconds=4.0))
    app.save_enrollment("Budi", src)
    with pytest.raises(ValueError):
        app.save_enrollment("Budi", src)
    assert app.save_enrollment("Budi", src, overwrite=True) == dirs[0] / "Budi.wav"


def test_process_rejects_files_that_are_not_audio(dirs, tmp_path):
    bad = tmp_path / "notes.wav"
    bad.write_text("not audio")
    with pytest.raises(ValueError):
        app.process(str(bad), 2, True, [], False)


def test_process_gives_every_run_its_own_session_dir(dirs, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "run", lambda mix, n_src, profiles, out_dir, finetuned=True: {"streams": []})
    monkeypatch.setattr(app.time, "strftime", lambda fmt: "20260101-000000")
    mix = str(_wav(tmp_path / "mix.wav", seconds=1.0))
    _, first = app.process(mix, 2, True, [], False)
    _, second = app.process(mix, 2, True, [], False)
    assert first != second


def test_share_auth_requires_a_password_env_var(monkeypatch):
    monkeypatch.delenv(app.SHARE_PASS_ENV, raising=False)
    with pytest.raises(SystemExit):
        app.share_auth()
    monkeypatch.setenv(app.SHARE_PASS_ENV, "rahasia-uji")
    assert app.share_auth() == (app.SHARE_USER, "rahasia-uji")


def test_ui_caches_get_channel_data_so_brave_does_not_hang_after_recording():
    """Gradio's WAV export calls getChannelData() per sample; Brave re-processes the whole buffer on each call."""
    head = app.build_ui().head or ""
    assert "AudioBuffer.prototype.getChannelData" in head and "WeakMap" in head


def test_duplicate_upload_leaves_the_file_being_served_untouched(tmp_path):
    """Gradio uploads each recording twice to a content-hash path; rewriting it truncates the browser's preview."""
    dest, dup = tmp_path / "audio.wav", tmp_path / "upload.tmp"
    dest.write_bytes(b"same-bytes")
    dup.write_bytes(b"same-bytes")
    before = dest.stat().st_mtime_ns
    with dest.open("rb"):
        app.move_new_uploads([str(dup)], [str(dest)])
    assert dest.read_bytes() == b"same-bytes" and dest.stat().st_mtime_ns == before
    assert not dup.exists()


def test_new_or_incomplete_uploads_are_still_moved(tmp_path):
    new, partial = tmp_path / "new.wav", tmp_path / "partial.wav"
    partial.write_bytes(b"sa")
    sources = [tmp_path / "a.tmp", tmp_path / "b.tmp"]
    for s in sources:
        s.write_bytes(b"same-bytes")
    app.move_new_uploads([str(s) for s in sources], [str(new), str(partial)])
    assert new.read_bytes() == partial.read_bytes() == b"same-bytes"


def test_build_ui_installs_the_duplicate_upload_guard():
    import gradio.routes
    app.build_ui()
    assert gradio.routes.move_uploaded_files_to_cache is app.move_new_uploads


def test_stream_text_warns_when_the_label_is_uncertain():
    stream = {"label": "Ana", "cosine": {"Ana": 0.385, "Cici": 0.387}, "confident": False, "runner_up": "Cici"}
    text = app.stream_text(2, stream)
    assert "Stream 2: Ana" in text and "kurang yakin" in text and "Cici" in text
    assert "kurang yakin" not in app.stream_text(2, {**stream, "confident": True})


def test_stream_text_for_an_unknown_voice():
    text = app.stream_text(1, {"label": None, "cosine": {}, "confident": None, "runner_up": None})
    assert "tidak dikenal" in text and "kurang yakin" not in text


def _profile_box(ui):
    return next(b for b in ui.blocks.values() if str(getattr(b, "label", "")).startswith("Profil"))


def test_no_profile_is_ticked_when_the_app_starts(dirs):
    """Extra profiles can take a stream's label, so the user ticks only who is in the recording."""
    _wav(dirs[0] / "Budi.wav")
    box = _profile_box(app.build_ui())
    assert [c[0] for c in box.choices] == ["Budi"] and not box.value


def test_refreshing_profiles_keeps_only_the_ticks_that_still_exist(dirs):
    _wav(dirs[0] / "Budi.wav")
    _wav(dirs[2] / "Celi" / "solo.wav")
    assert app.profile_choices(True, ["Budi", "Celi"]) == (["Budi", "Celi"], ["Budi", "Celi"])
    assert app.profile_choices(False, ["Budi", "Celi"]) == (["Budi"], ["Budi"])
    assert app.profile_choices(True, None) == (["Budi", "Celi"], [])
