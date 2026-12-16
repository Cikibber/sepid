"""SepID local testing app (Gradio): enroll voices, record a real mixture, separate + label, give feedback.

Run:  python app.py            -> http://127.0.0.1:7860 (this PC only)
      python app.py --share    -> also a temporary public https link (phones / teammates at home).
                                  Needs env SEPID_PASS (login user "sepid"); share the link + password
                                  with the team only. Audio passes Gradio's relay over https.
Testing tool only: the Hallmark + Astryx UI rule is waived for it by the user (final demo UI comes later).
Everything is saved under data/real/: enroll/<name>.wav and sessions/<time>/ (mix, streams, report, feedback).
"""
import argparse
import json
import logging
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from sepid2.separate import SR_IN
from sepid2.speakers import embed
from sepid2.try_real import load_mono16, run

REAL_DIR = Path("data/real")
ENROLL_DIR = REAL_DIR / "enroll"
SESSIONS_DIR = REAL_DIR / "sessions"
TEAM_DIR = Path("data/clean_16k")  # <speaker>/solo.wav: the team's clean solo recordings
MIN_ENROLL_S = 3.0
MAX_ENROLL_S = 60.0
MAX_NAME_LEN = 40
SHARE_USER = "sepid"
SHARE_PASS_ENV = "SEPID_PASS"
MAX_MIX_S = 40.0  # ~5.7 GB peak RAM for a 40 s 4-speaker mix on CPU
MAX_STREAMS = 4
TRUTH_EXTRA = ["orang lain (tidak terdaftar)", "masih campur", "hening / rusak"]
# Gradio's recorder calls getChannelData() once per sample when it writes the WAV. Brave's fingerprint protection
# re-processes the whole buffer on every call: the tab hangs and the audio fades to silence. Per spec the call
# returns the same array each time, so one cached call per buffer and channel is equivalent.
AUDIO_HEAD = """<script>
(() => {
  const original = AudioBuffer.prototype.getChannelData;
  const cache = new WeakMap();
  AudioBuffer.prototype.getChannelData = function (channel) {
    let channels = cache.get(this);
    if (!channels) cache.set(this, (channels = new Map()));
    if (!channels.has(channel)) channels.set(channel, original.call(this, channel));
    return channels.get(channel);
  };
})();
</script>"""
log = logging.getLogger("sepid.app")


def safe_name(raw: str) -> str:
    """'  Ibu Ani ' -> 'Ibu_Ani'; keeps letters, digits, '_' and '-' only."""
    name = re.sub(r"[^A-Za-z0-9_-]", "", re.sub(r"\s+", "_", (raw or "").strip()))[:MAX_NAME_LEN]
    if not name:
        raise ValueError("nama kosong: pakai huruf atau angka")
    return name


def audio_seconds(path: str) -> float:
    """Duration from the file header, before decoding anything (huge uploads never reach RAM)."""
    try:
        info = sf.info(path)
    except (sf.LibsndfileError, RuntimeError) as e:
        raise ValueError("file ini bukan audio yang bisa dibaca (pakai WAV/FLAC/OGG)") from e
    return info.frames / info.samplerate


def save_enrollment(raw_name: str, audio_path: str, overwrite: bool = False) -> Path:
    """Store an enrollment recording as ENROLL_DIR/<name>.wav (mono 16 kHz)."""
    name = safe_name(raw_name)
    out = ENROLL_DIR / f"{name}.wav"
    if out.exists() and not overwrite:
        raise ValueError(f"profil {name} sudah ada: centang 'Timpa profil lama' atau pakai nama lain")
    seconds = audio_seconds(audio_path)
    if not MIN_ENROLL_S <= seconds <= MAX_ENROLL_S:
        raise ValueError(f"rekaman enrollment {seconds:.1f} s, harus {MIN_ENROLL_S:.0f}-{MAX_ENROLL_S:.0f} s")
    x = load_mono16(Path(audio_path))
    ENROLL_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(out, x.astype(np.float32), SR_IN)
    return out


def list_profiles(include_team: bool) -> dict[str, Path]:
    """Name -> enrollment wav: own recordings, plus the team's solo.wav files when include_team."""
    found = {p.stem: p for p in sorted(ENROLL_DIR.glob("*.wav"))} if ENROLL_DIR.is_dir() else {}
    if include_team and TEAM_DIR.is_dir():
        for p in sorted(TEAM_DIR.glob("*/solo.wav")):
            found.setdefault(p.parent.name, p)
    return found


def profile_choices(include_team: bool, ticked: list[str] | None) -> tuple[list[str], list[str]]:
    """(all profile names, the ticked ones that still exist)."""
    names = list(list_profiles(include_team))
    return names, [n for n in names if n in (ticked or [])]


def process(mix_path: str, n_src: int, finetuned: bool, names: list[str], include_team: bool) -> tuple[dict, Path]:
    """Save the mixture as a new session, separate + label against the chosen profiles. -> (report, session dir)."""
    seconds = audio_seconds(mix_path)
    if seconds > MAX_MIX_S:
        raise ValueError(f"rekaman {seconds:.0f} s terlalu panjang, maksimal {MAX_MIX_S:.0f} s (batas RAM)")
    mix = load_mono16(Path(mix_path))
    available = list_profiles(include_team)
    profiles = {n: embed(load_mono16(available[n])) for n in names if n in available}
    session = SESSIONS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    session.mkdir(parents=True)
    sf.write(session / "mix.wav", mix.astype(np.float32), SR_IN)
    return run(mix, int(n_src), profiles, session, finetuned=finetuned), session


def stream_text(k: int, stream: dict) -> str:
    """Markdown caption of stream k (1-based): label, warning when another profile fits about as well, cosines."""
    cos = ", ".join(f"{n} {v:.2f}" for n, v in sorted(stream["cosine"].items(), key=lambda t: -t[1]))
    warning = (f"  \n⚠️ **kurang yakin**: hampir sama mirip dengan {stream['runner_up']}, dengarkan dulu"
               if stream.get("confident") is False else "")
    return f"**Stream {k}: {stream['label'] or 'tidak dikenal'}**{warning}  \ncosine: {cos or '-'}"


def save_feedback(session: Path, truth: list[str], note: str) -> Path:
    """What the listener says each stream really is, next to the session's report."""
    out = Path(session) / "feedback.json"
    out.write_text(json.dumps({"truth": list(truth), "note": note}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def share_auth() -> tuple[str, str]:
    """(user, password) for the public --share link; the password only ever comes from $SEPID_PASS."""
    password = os.environ.get(SHARE_PASS_ENV, "")
    if len(password) < 8:
        raise SystemExit(f"--share needs a password of 8+ characters in env {SHARE_PASS_ENV} (login user "
                         f"'{SHARE_USER}'), e.g. PowerShell: $env:{SHARE_PASS_ENV}='...'")
    return SHARE_USER, password


def move_new_uploads(files: list[str], destinations: list[str]) -> None:
    """Gradio's upload mover, minus rewriting a file that is already there.

    Gradio uploads every recording twice to the same content-hash path. On Windows the second one is copied over
    the first while the browser is loading it, so the player gets a truncated file and shows 0:00.
    """
    for src, dest in zip(files, destinations, strict=True):
        if os.path.exists(dest) and os.path.getsize(dest) == os.path.getsize(src):
            os.remove(src)
        else:
            shutil.move(src, dest)


def build_ui():
    import gradio as gr
    import gradio.routes

    # ponytail: patches a Gradio 5.50 internal; drop it once Gradio stops overwriting duplicate uploads.
    gradio.routes.move_uploaded_files_to_cache = move_new_uploads

    def names_update(include_team, ticked):
        names, kept = profile_choices(include_team, ticked)
        return gr.update(choices=names, value=kept)

    def do_enroll(name, audio, overwrite, include_team, ticked):
        if not audio:
            raise gr.Error("rekam atau unggah suara dulu")
        try:
            out = save_enrollment(name, audio, overwrite=overwrite)
        except ValueError as e:
            raise gr.Error(str(e)) from e
        return f"Tersimpan: {out}", names_update(include_team, ticked)

    def do_process(audio, n_src, model, names, include_team):
        if not audio:
            raise gr.Error("rekam atau unggah campuran dulu")
        try:
            report, session = process(audio, int(n_src), model.startswith("Fine"), names or [], include_team)
        except ValueError as e:
            raise gr.Error(str(e)) from e
        except Exception as e:  # out of memory, model errors: show a message, keep the trace in the console
            log.exception("separation failed")
            raise gr.Error(f"pemisahan gagal ({type(e).__name__}), lihat konsol") from e
        choices = (names or []) + TRUTH_EXTRA
        players, labels, truths = [], [], []
        for k in range(MAX_STREAMS):
            if k < len(report["streams"]):
                s = report["streams"][k]
                players.append(gr.update(value=str(session / s["file"]), visible=True))
                labels.append(gr.update(value=stream_text(k + 1, s), visible=True))
                truths.append(gr.update(choices=choices, value=s["label"] or TRUTH_EXTRA[0], visible=True))
            else:
                players.append(gr.update(value=None, visible=False))
                labels.append(gr.update(visible=False))
                truths.append(gr.update(visible=False))
        info = f"Sesi {session.name}: {report['duration_s']:.1f} s audio, pemisahan {report['separate_s']:.1f} s"
        return [str(session), info, *players, *labels, *truths]

    def do_feedback(session, note, *truth):
        if not session:
            raise gr.Error("proses rekaman dulu")
        try:
            n = len(json.loads((Path(session) / "report.json").read_text(encoding="utf-8"))["streams"])
        except (OSError, ValueError, KeyError) as e:
            raise gr.Error("laporan sesi tidak ditemukan, proses ulang rekamannya") from e
        return f"Feedback tersimpan: {save_feedback(Path(session), list(truth[:n]), note or '')}"

    with gr.Blocks(title="SepID - uji rekaman asli", analytics_enabled=False, head=AUDIO_HEAD) as ui:
        gr.Markdown("# SepID - uji rekaman asli\nPisahkan suara beberapa orang dari satu rekaman, "
                    "lalu beri label siapa yang bicara di tiap stream.")
        include_team = gr.Checkbox(value=True, label="Sertakan profil tim (data/clean_16k/*/solo.wav)")
        with gr.Tab("1. Daftarkan suara"):
            gr.Markdown(f"Satu orang bicara **sendirian** {MIN_ENROLL_S:.0f}-30 detik, HP dan ruangan sama "
                        "dengan rekaman campuran.")
            name = gr.Textbox(label="Nama")
            enroll_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Suara enrollment")
            overwrite = gr.Checkbox(value=False, label="Timpa profil lama dengan nama yang sama")
            enroll_btn = gr.Button("Simpan profil", variant="primary")
            enroll_msg = gr.Markdown()
        with gr.Tab("2. Pisahkan rekaman"):
            gr.Markdown(f"Beberapa orang bicara **bersamaan**, maksimal {MAX_MIX_S:.0f} detik.")
            mix_audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Rekaman campuran")
            with gr.Row():
                n_src = gr.Radio([2, 3, 4], value=2, label="Jumlah orang yang bicara")
                model = gr.Radio(["Fine-tuned (IndoMix)", "Pretrained (Inggris)"], value="Fine-tuned (IndoMix)",
                                 label="Model")
            names = gr.CheckboxGroup(choices=list(list_profiles(True)), value=[],
                                     label="Profil: centang hanya orang yang bicara di rekaman (kosong = tanpa nama)")
            run_btn = gr.Button("Pisahkan", variant="primary")
            info = gr.Markdown()
            session = gr.State("")
            players, labels, truths = [], [], []
            for k in range(MAX_STREAMS):
                with gr.Row():
                    with gr.Column(scale=2):
                        labels.append(gr.Markdown(visible=False))
                        players.append(gr.Audio(visible=False, interactive=False, label=f"Stream {k + 1}"))
                    truths.append(gr.Dropdown(visible=False, label="Sebenarnya ini siapa?", scale=1,
                                              allow_custom_value=True))
            note = gr.Textbox(label="Catatan (opsional)")
            fb_btn = gr.Button("Simpan feedback")
            fb_msg = gr.Markdown()
        include_team.change(names_update, [include_team, names], names)
        enroll_btn.click(do_enroll, [name, enroll_audio, overwrite, include_team, names], [enroll_msg, names])
        run_btn.click(do_process, [mix_audio, n_src, model, names, include_team],
                      [session, info, *players, *labels, *truths])
        fb_btn.click(do_feedback, [session, note, *truths], fb_msg)
    return ui


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--share", action="store_true", help="temporary public https link (team only)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=a.port, share=a.share, auth=share_auth() if a.share else None,
        max_file_size="50mb")


if __name__ == "__main__":
    main()
