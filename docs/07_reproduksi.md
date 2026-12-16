# 07. Reproduksi

Lingkungan yang dipakai: Windows 11, Python 3.12, torch 2.8.0 (CPU), SpeechBrain 1.1.2. Fine-tuning di Kaggle (T4).

```powershell
pip install -r requirements.txt
python -m pytest -q
```

Rekaman suara tidak ada di repo. Untuk mengulang dengan suara sendiri, taruh WAV di `data/` dengan nama `<nama>.wav`,
`<nama> speaker.wav`, atau `<nama> audiens sesi N.wav`, lalu sesuaikan nama pembicara di `prepare_data.py` dan `make_mix.py`.

| Langkah | Perintah | Hasil |
|---|---|---|
| Bersihkan rekaman | `python prepare_data.py` | `data/clean_16k/` |
| Campuran satu target | `python make_mix.py` | `data/mixtures/`, `data/train/` |
| Campuran 4 pembicara | `python make_mix_party.py` | `data/party/` |
| CEEMDAN, sekitar 7 menit per campuran per core | `python ceemdan_pre.py data/mixtures`, lalu `python ceemdan_pre.py data/party` | `data/cache/ceemdan/` |
| Evaluasi satu target (E1–E2) | `python evaluate.py`, lalu `python report.py` | `data/mixtures/results.*` |
| Evaluasi 4 pembicara (E3–E4) | `python evaluate_party.py` | `data/party/results.*` |
| Evaluasi 2 pembicara (E6) | `python evaluate_party2.py --n-src 2` | `data/party/results_2spk.*` |
| Evaluasi 3 pembicara (E6) | `python evaluate_party2.py --n-src 3` | `data/party/results_3spk.*` |
| Satu rekaman asli | `python -m sepid2.try_real mix.wav -n 2 --enroll Ana=ana.wav --enroll Budi=budi.wav` | `data/real_test/run/` |

## Fine-tuning (E5, E7)
Notebook: `data/external/kaggle_upload/`. Langkah lengkap: [kaggle_finetune.md](v2/kaggle_finetune.md). IndoMix dibuat ulang
di Kaggle dari Common Voice.

Taruh bobot di `pretrained_models/finetuned/ft2b_best.ckpt`, `ft3_best.ckpt`, dan `ft4_best.ckpt`, atau arahkan lewat `SEPID_FINETUNED_CKPT`
(2 pembicara), `SEPID_FINETUNED_CKPT3` (3), dan `SEPID_FINETUNED_CKPT4` (4). Tanpa bobot, pakai `finetuned=False` atau `--pretrained`.
