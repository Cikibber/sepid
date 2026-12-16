# SepID v2

Pemisahan dan pengenalan suara pembicara dari rekaman **satu mikrofon** berbahasa Indonesia (*cocktail party problem*).

Proyek ini dimulai sebagai pipeline **DSP murni tanpa AI** (CEEMDAN-Kurtosis, NMF, Envelope Swap). Eksperimen menunjukkan
pipeline itu tidak lebih baik dari NMF biasa, jadi SepID v2 memakai model neural: **SepFormer** memisahkan suara, lalu
**ECAPA-TDNN** mencocokkan tiap suara dengan profil orang yang sudah terdaftar (*Separate-then-Select*).
Pipeline v1 tetap ada di repo ini sebagai pembanding.

## Model yang dipakai sekarang

| Jumlah orang | Model | SI-SNRi IndoMix test | SI-SNRi rekaman sendiri, 8 orang | Label benar, rekaman sendiri |
|---|---|---|---|---|
| 2 | ft2b | 15,56 dB | 13,84 dB | 95,6% |
| 3 | ft3 | 12,60 dB | 11,17 dB | 89,8% |
| 4 | ft4 | 8,84 dB | 6,40 dB | 68,9% |

Penjelasan tiap model dan riwayat fine-tuning: [09 Rekap model](docs/09_rekap_model.md).

## Hasil utama: DSP dibanding neural

Empat pembicara bersamaan, 12 campuran, SDRi = peningkatan terhadap campuran mentah (lebih tinggi lebih baik):

| Metode | Jenis | SDRi (dB) | SI-SNRi (dB) |
|---|---|---|---|
| SepID v1 (CEEMDAN + NMF + Envelope Swap) | DSP, buta | 0,76 | −4,34 |
| NMF buta + MFCC (baseline) | DSP, buta | 0,80 | −3,74 |
| NMF terawasi | DSP, kenal pembicara | 1,38 | 0,73 |
| SepFormer bertahap, pretrained Inggris | neural | 3,46 | 3,14 |
| **SepFormer bertahap, fine-tuned IndoMix** | neural | **5,06** | **4,46** |
| Oracle mask (batas atas) | acuan | 13,15 | 12,95 |

Model terbaru khusus 4 pembicara (ft4), dibandingkan dengan SepFormer bertahap fine-tuned pada benchmark lain yang seimbang
gender: IndoMix 5,27 → **8,84 dB** dan rekaman sendiri dari 8 orang 4,18 → **6,40 dB** SI-SNRi
([E11](docs/05_hasil_eksperimen.md)). Empat perempuan bersamaan masih sulit (2,55 dB pada rekaman sendiri).

Fine-tuning pada data uji IndoMix (Common Voice Indonesia): 2 pembicara 8,91 → **15,11 dB**, 3 pembicara 7,10 → **12,90 dB**.
Data uji hanya memuat 4 pembicara dan campurannya saling berkorelasi, jadi angka tabel di atas bersifat indikatif.

## Dokumentasi

| Dokumen | Isi |
|---|---|
| [01 Riwayat proyek](docs/01_riwayat_proyek.md) | Linimasa dari September 2026 sampai v2, dan daftar checkpoint |
| [02 Metode v1 (DSP)](docs/02_metode_v1_dsp.md) | Pipeline DSP, parameter, dan cara kerjanya |
| [03 Alasan migrasi](docs/03_alasan_migrasi.md) | Kenapa pindah dari DSP murni ke model neural |
| [04 Metode v2](docs/04_metode_v2.md) | Arsitektur, IndoMix, fine-tuning, aplikasi uji |
| [05 Hasil eksperimen](docs/05_hasil_eksperimen.md) | Semua tabel hasil, termasuk hasil negatif |
| [06 Data dan etika](docs/06_data_dan_etika.md) | Dataset, pembagian data, privasi |
| [07 Reproduksi](docs/07_reproduksi.md) | Perintah untuk mengulang tiap eksperimen |
| [08 Bahan paper](docs/08_bahan_paper.md) | Klaim, pertanyaan penelitian, keterbatasan, pustaka |
| [09 Rekap model](docs/09_rekap_model.md) | Semua model, hasil fine-tuning, dan model yang dipakai sekarang |
| [docs/v2/](docs/v2/PLAN.md) | Rencana kerja, protokol rekaman, formulir persetujuan, catatan Kaggle |

## Mulai cepat

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
python app.py          # http://127.0.0.1:7860
```

Bobot hasil fine-tune tidak ada di repo (113 MB per file, di atas batas GitHub). Minta filenya ke tim
([daftar file](docs/09_rekap_model.md#file-bobot)), atau pilih model **Pretrained (Inggris)** di aplikasi. Rekaman suara juga tidak dipublikasikan; lihat [06 Data dan etika](docs/06_data_dan_etika.md).

## Struktur

- `sepid2/`: kode v2 (pemisahan, profil suara, IndoMix, fine-tuning, uji rekaman asli)
- `app.py`: aplikasi uji lokal (Gradio)
- `prepare_data.py`, `make_mix*.py`: persiapan data dan campuran uji
- `nmf_baseline.py`, `ceemdan_pre.py`, `envelope_swap.py`, `blind_nmf.py`, `sepid_pipeline.py`: pipeline v1
- `evaluate*.py`, `report.py`: evaluasi
- `data/`: hanya metadata dan tabel hasil
- `join3audio.ipynb`: notebook awal proyek

## Lisensi

Belum ditetapkan; semua hak dilindungi. Lihat [LICENSE](LICENSE).
