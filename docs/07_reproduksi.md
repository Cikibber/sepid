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

## Benchmark seimbang gender (E9–E11)
`data/external/cv22_id` adalah Common Voice Indonesia hasil `python -m sepid2.cv_mirror`.

| Langkah | Perintah |
|---|---|
| Buat campuran valid dan test | `python -m sepid2.benchmark build data/external/cv22_id data/external/bench` |
| Campuran rekaman sendiri | `python -m sepid2.team_mix data/real/people.json data/real/team_bench` |
| Pretrained | `python -m sepid2.benchmark eval data/external/bench test --name pretrained --pretrained` |
| ft2b dan ft3, 4 orang bertahap 2+2 | `python -m sepid2.benchmark eval data/external/bench test --name ft2b_ft3 --bisect` |
| ft4 | `python -m sepid2.benchmark eval data/external/bench test --name ft4 --n-src 4` |
| Tabel ringkasan | `python -m sepid2.benchmark report test` |

Untuk rekaman sendiri, ganti `data/external/bench test` dengan `data/real/team_bench team`. Hasil ditulis ke `data/bench/`.

## Aplikasi uji
1. Taruh tiga file bobot di `pretrained_models/finetuned/` ([daftar dan hash](09_rekap_model.md#file-bobot)).
2. Jalankan `python app.py`, lalu buka http://127.0.0.1:7860.
3. Daftarkan suara tiap orang, rekam atau unggah campuran (maksimal 40 detik), pilih jumlah orang, lalu proses.
4. Centang hanya profil orang yang bicara di rekaman. Tanpa centang, suara tetap dipisahkan tetapi tidak diberi nama.

Volume hasil disamakan agar suara yang pelan mudah didengar (penguatan maksimal 12 dB). Ini hanya untuk didengarkan:
pelabelan memakai keluaran asli, dan angka evaluasi tidak berubah.

Pada laptop uji (CPU), rekaman 20–30 detik diproses dalam sekitar 18–28 detik. Campuran 4 orang memakai RAM sekitar 5 GB.

## Fine-tuning (E5, E7, E11)
Notebook: `data/external/kaggle_upload/`. Langkah lengkap: [kaggle_finetune.md](v2/kaggle_finetune.md). IndoMix dibuat ulang
di Kaggle dari Common Voice.

Taruh bobot di `pretrained_models/finetuned/ft2b_best.ckpt`, `ft3_best.ckpt`, dan `ft4_best.ckpt`, atau arahkan lewat `SEPID_FINETUNED_CKPT`
(2 pembicara), `SEPID_FINETUNED_CKPT3` (3), dan `SEPID_FINETUNED_CKPT4` (4). Tanpa bobot, pakai `finetuned=False` atau `--pretrained`.
