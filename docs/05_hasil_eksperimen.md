# 05. Hasil eksperimen

Semua nilai dalam dB kecuali disebut lain; lebih tinggi lebih baik. CI = selang kepercayaan bootstrap 95%.
Tabel lengkap dan data mentah (CSV) ada di [`data/mixtures/`](../data/mixtures/results.md) dan
[`data/party/`](../data/party/results.md).

## Ringkasan

| # | Pertanyaan | Jawaban |
|---|---|---|
| E1 | Apakah data dan metrik bisa dipercaya? | Ya: batas bawah dan batas atas sesuai teori |
| E2 | Apakah SepID v1 lebih baik dari NMF, satu target? | Tidak terbukti |
| E3 | Apakah SepID v1 bisa memisahkan 4 orang tanpa mengenal suaranya? | Hampir tidak |
| E4 | Apakah SepFormer lebih baik pada data yang sama? | Ya, jelas |
| E5 | Apakah fine-tuning bahasa Indonesia membantu di IndoMix? | Ya, sekitar +6 dB |
| E6 | Apakah peningkatan itu pindah ke rekaman kami? | Sebagian: 3 dan 4 pembicara ya, 2 pembicara tidak |
| E7 | Apakah augmentasi ruangan membantu? | Tidak di rekaman kami |
| E8 | Bagaimana pada percakapan sungguhan? | Laki-laki dan perempuan terpisah baik; dua suara perempuan yang mirip masih sulit |

## E1–E2. Satu target, 3 penyela (36 campuran, dibagi per sesi)

SDRi pada tiap tingkat kesulitan (SIR = kekerasan target dibanding gabungan penyela):

| Metode | SIR −5 | SIR 0 | SIR +5 |
|---|---|---|---|
| NMF terawasi (Baseline 1) | 2,91 ± 1,73 | 2,01 ± 1,51 | −0,24 ± 1,23 |
| CEEMDAN + NMF (Baseline 2) | 2,84 ± 1,66 | 1,95 ± 1,47 | −0,26 ± 1,22 |
| NMF + Envelope Swap | 2,91 ± 1,73 | 2,01 ± 1,51 | −0,24 ± 1,23 |
| SepID v1 lengkap | 2,84 ± 1,66 | 1,95 ± 1,47 | −0,26 ± 1,22 |
| Oracle mask | 14,01 ± 0,78 | 11,73 ± 0,68 | 9,64 ± 0,59 |

![SDRi per metode](../data/mixtures/sdr_improvement.png)

- SepID v1 dibanding Baseline 1: SDR −0,05 [−0,11; +0,01], SI-SNR −0,01 [−0,05; +0,02].
- Pada SIR +5, semua metode NMF justru sedikit menurunkan kualitas.

### Versi awal dengan pembagian 70/30 (10 Desember)
Data latih dan uji berasal dari rekaman yang sama; 18 campuran. Nilainya SDR, bukan SDRi. Hanya batas bawah dan atas yang
masih tersimpan (`results_bounds.csv`); angka metode diambil dari catatan sesi kerja.

| Metode | SIR −5 | SIR 0 | SIR +5 |
|---|---|---|---|
| Campuran | −4,81 | 0,10 | 5,06 |
| NMF terawasi | −2,19 | 2,50 | 6,15 |
| SepID v1 lengkap | −2,38 | 2,40 | 6,07 |
| Oracle mask | 7,63 | 10,27 | 13,16 |

## E3–E4. Empat pembicara bersamaan (12 campuran)

| Metode | SDR | SIR | SAR | SDRi | SI-SNRi |
|---|---|---|---|---|---|
| NMF buta + MFCC | −3,86 | −1,33 | 4,54 | 0,80 ± 1,86 | −3,74 ± 4,89 |
| CEEMDAN + NMF + MFCC | −4,05 | −1,49 | 4,41 | 0,61 ± 1,85 | −4,15 ± 4,68 |
| NMF + envelope + Swap | −4,13 | −0,93 | 4,05 | 0,52 ± 2,21 | −4,56 ± 4,44 |
| SepID v1 buta | −3,90 | −0,35 | 3,92 | 0,76 ± 2,31 | −4,34 ± 4,26 |
| NMF terawasi | −3,28 | −1,34 | 5,05 | 1,38 ± 1,43 | 0,73 ± 1,44 |
| SepFormer 3 keluaran, pretrained | −3,57 | 3,42 | 1,00 | 1,08 ± 10,85 | 6,40 ± 2,24 |
| SepFormer 2+2, pretrained | −1,20 | 1,01 | 6,17 | 3,46 ± 2,70 | 3,14 ± 2,65 |
| **SepFormer 2+2, ft2b** | **0,41** | 4,60 | 4,51 | **5,06 ± 3,40** | **4,46 ± 3,64** |
| SepFormer 2+2, ft2aug | 0,25 | 4,76 | 4,18 | 4,90 ± 3,85 | 4,24 ± 4,21 |
| Oracle mask | 8,49 | 12,97 | 10,65 | 13,15 ± 0,74 | 12,95 ± 0,74 |

SepFormer 3 keluaran selalu kehilangan satu dari empat orang, jadi SI-SNRi-nya tidak adil dibandingkan langsung.

SDRi per pembicara:

| Metode | Bentley (L) | Celi (P) | Wesley (L) | William (L) |
|---|---|---|---|---|
| SepID v1 buta | 0,54 | 0,61 | 2,35 | −0,47 |
| NMF terawasi | 1,54 | 2,93 | 0,68 | 0,36 |
| SepFormer 2+2, pretrained | 3,27 | 4,17 | 0,55 | 5,83 |
| SepFormer 2+2, ft2b | 4,00 | 7,98 | 0,81 | 7,47 |

Akurasi label ECAPA (pendaftaran 10 detik dari sesi lain; tebakan acak 25%): pretrained 42/48 = 88%, ft2b 46/48 = 96%,
ft2aug 44/48 = 92%.

### Versi awal dengan pembagian 70/30 (10 Desember)
Dari catatan sesi kerja, SDRi: NMF buta 0,62; CEEMDAN + NMF 0,14; NMF + envelope + Swap 0,57; SepID v1 0,36;
NMF terawasi 2,58; oracle 12,43. NMF terawasi turun menjadi 1,38 setelah data dibagi per sesi. Campuran ujinya juga
berubah, jadi penurunan itu tidak bisa seluruhnya dikaitkan dengan kebocoran data.

## E5. Fine-tuning pada data uji IndoMix (SI-SNRi)

| Model | Pretrained | Fine-tuned | Selisih |
|---|---|---|---|
| 2 pembicara (813 campuran) | 8,91 | **15,11** (ft2b) | +6,20 |
| 3 pembicara (728 campuran) | 7,10 | **12,90** (ft3) | +5,80 |

Uji 2 pembicara per gender, ft2b (F = perempuan, M = laki-laki, U = tidak diketahui):

| FF | FM | FU | MM | MU | UU |
|---|---|---|---|---|---|
| 15,22 | 16,34 | 15,79 | 14,74 | 15,00 | 14,78 |

Uji 3 pembicara per gender:

| | FFF | FFM | FFU | FMM | FMU | FUU | MMM | MMU | MUU | UUU |
|---|---|---|---|---|---|---|---|---|---|---|
| Pretrained | 11,73 | 9,44 | 8,93 | 8,82 | 8,89 | 7,77 | 6,49 | 6,51 | 6,10 | 6,82 |
| ft3 | **7,70** | 10,95 | 11,74 | 15,06 | 13,55 | 13,00 | 13,54 | 13,26 | 12,56 | 12,24 |

**Tiga perempuan (FFF) adalah satu-satunya kelompok yang memburuk.** Jumlah campuran per kelompok tidak tercatat, jadi
angka kelompok kecil bisa tidak stabil.

SI-SNRi validasi per epoch:

| Run | Awal | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| ft2 (1 epoch) | 5,97 | 12,26 | | | | | |
| ft2b (lanjutan ft2) | 12,26 | 12,79 | 12,93 | 13,28 | 13,33 | 13,44 | 13,47 |
| ft2aug (validasi teraugmentasi) | 7,77 | 9,12 | 9,18 | 9,30 | 9,37 | | |
| ft3 | 4,45 | 10,25 | 10,77 | 10,90 | 11,02 | 11,09 | 11,19 |

Riwayat lengkap: `pretrained_models/finetuned/summary_*.json`.

## E6. Rekaman tim, 2 dan 3 pembicara

| Kasus | Pretrained SI-SNRi | Fine-tuned SI-SNRi | Selisih (CI 95%) | Label benar (pre / ft) |
|---|---|---|---|---|
| 2 pembicara (72 pasangan) | 12,62 ± 4,70 | 12,54 ± 4,91 | −0,08 [−0,87; +0,70] | 100% / 99% |
| 3 pembicara (48 kombinasi) | 9,98 ± 3,15 | 10,88 ± 4,18 | **+0,90 [+0,19; +1,60]** | 100% / 100% |

## E7. Augmentasi ruangan (ft2aug)

| Uji (SI-SNRi) | ft2b | ft2aug |
|---|---|---|
| IndoMix bersih | 15,11 | 15,17 |
| IndoMix dengan gema dan bising | 8,84 | **10,42** |
| Rekaman tim, 2 pembicara | 12,54 | 12,06 |
| Rekaman tim, 4 pembicara | 4,46 | 4,24 |

Pada 4 pembicara, ft2aug dikurangi ft2b: SI-SNR −0,23 [−0,61; +0,16]. Augmentasi membantu pada kondisi yang sama dengan
latihannya, tetapi tidak pada rekaman tim. ft2b tetap dipakai.

## E8. Percakapan sungguhan (awal, 2 sesi)
Direkam lewat aplikasi uji. Tidak ada suara acuan per orang, jadi SDR tidak bisa dihitung; label dinilai oleh pendengar.
P1 laki-laki; P5 dan P6 perempuan (identitas disamarkan).

| Sesi | Durasi | Waktu pemisahan | Label benar | Cosine ke profil yang benar |
|---|---|---|---|---|
| P1 + P5 | 36,7 s | 29,5 s | 2/2 | P1 0,76; P5 0,73 |
| P1 + P5 + P6 | 32,7 s | 25,8 s | 3/3 | P1 0,78; **P5 0,385**; P6 0,60 |

Pada sesi kedua, suara P5 sama miripnya dengan profil P6 (0,387). Labelnya benar hanya karena pencocokan satu-ke-satu.

Uji lanjutan mencampur rekaman pendaftaran mereka secara digital (potongan 15 detik, satu campuran per pasangan):

| Campuran | Pretrained SI-SNRi | Fine-tuned SI-SNRi |
|---|---|---|
| P1 + P5 | 16,9; 16,9 | 19,7; 19,8 |
| P1 + P6 | 20,6; 21,2 | 21,4; 22,1 |
| **P5 + P6** | 4,5; 4,5 | **5,2; 5,2** |

Pada tiga campuran P1 + P5 + P6 dengan ft3, P1 naik 15,1–16,9 dB, sedangkan P5 dan P6 hanya 4,3–7,8 dB. Kemiripan profil
P5–P6 adalah 0,69, sedangkan P1 dengan keduanya 0,20–0,27. Angka ini dari skrip sekali pakai dengan sangat sedikit
campuran, jadi harus diulang sebelum masuk paper.

## Batasan yang berlaku untuk semua hasil
- Rekaman tim hanya memuat 4 pembicara (1 perempuan). Tiap orang direkam terpisah lalu dicampur secara digital.
- Campuran memakai ulang potongan rekaman yang sama, jadi CI terlalu optimis.
- SepFormer bekerja pada 8 kHz, sedangkan acuan rekaman tim 16 kHz: isi di atas 4 kHz dihitung sebagai kesalahan.
- Pencocokan label pada E4 dan E6 dipaksa satu-ke-satu tanpa penolakan suara asing.
- Uji dengar (MOS) sudah disiapkan, tetapi belum dilakukan.
