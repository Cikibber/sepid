# 05. Hasil eksperimen

Semua nilai dalam dB kecuali disebut lain; lebih tinggi lebih baik. CI = selang kepercayaan bootstrap 95%.
Tabel lengkap dan data mentah (CSV) ada di [`data/mixtures/`](../data/mixtures/results.md) dan
[`data/party/`](../data/party/results.md).

Rekap per model dan model yang dipakai sekarang: [09 Rekap model](09_rekap_model.md).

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
| E9 | Apakah hasilnya merata untuk semua kombinasi gender? | Semua kombinasi membaik; 4 pembicara paling lemah, terutama empat perempuan |
| E10 | Apakah fine-tuning juga membantu pada rekaman sendiri dengan 8 orang? | Ya, di semua kombinasi; untuk 4 pembicara hasilnya masih rendah |
| E11 | Apakah model khusus 4 pembicara lebih baik dari cara bertahap 2+2? | Ya, di semua kombinasi; empat perempuan tetap paling sulit |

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

Angka FFF di tabel ini **tidak bisa dijadikan kesimpulan**: data uji itu hanya punya 4 perempuan berlabel, jadi paling
banyak 4 trio berbeda. Uji ulang yang seimbang (E9, 8 perempuan, 41 campuran) menunjukkan FFF **membaik** 5,32 dB.

SI-SNRi validasi per epoch:

| Run | Awal | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| ft2 (1 epoch) | 5,97 | 12,26 | | | | | |
| ft2b (lanjutan ft2) | 12,26 | 12,79 | 12,93 | 13,28 | 13,33 | 13,44 | 13,47 |
| ft2aug (validasi teraugmentasi) | 7,77 | 9,12 | 9,18 | 9,30 | 9,37 | | |
| ft3 | 4,45 | 10,25 | 10,77 | 10,90 | 11,02 | 11,09 | 11,19 |
| ft4 | 3,97 | 6,87 | 7,01 | 7,69 | 7,77 | 7,75 | |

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

## E9. Benchmark seimbang gender dan tanda "kurang yakin"
Data uji IndoMix dibuat ulang dengan jumlah campuran yang hampir sama per kombinasi gender (`sepid2/benchmark.py`; 8 perempuan,
28 laki-laki). Gender memakai label, atau nada suara jika label tidak ada. Pada E9 dan E10, "fine-tuned" untuk 4 pembicara
berarti ft2b bertahap 2+2; hasil ft4 ada di E11. SI-SNRi pada test:

| Pembicara | Kombinasi | Campuran | Pretrained | Fine-tuned | Selisih (CI 95%) |
|---|---|---|---|---|---|
| 2 | FF | 55 | 9,82 | 14,79 | +4,96 [+3,74; +6,36] |
| 2 | FM | 54 | 11,72 | 17,52 | +5,80 [+4,69; +7,11] |
| 2 | MM | 56 | 6,58 | 14,42 | +7,84 [+6,63; +8,99] |
| 3 | FFF | 41 | 4,90 | 10,22 | +5,32 [+4,46; +6,16] |
| 3 | FFM | 42 | 7,87 | 13,08 | +5,21 [+4,36; +6,04] |
| 3 | FMM | 46 | 7,88 | 14,05 | +6,17 [+5,29; +7,04] |
| 3 | MMM | 40 | 5,50 | 12,88 | +7,37 [+6,09; +8,73] |
| 4 | FFFF | 34 | 2,78 | 3,88 | +1,09 [+0,52; +1,72] |
| 4 | FFFM | 28 | 2,83 | 5,28 | +2,45 [+1,58; +3,30] |
| 4 | FFMM | 32 | 3,45 | 6,51 | +3,07 [+2,19; +3,96] |
| 4 | FMMM | 29 | 3,09 | 5,82 | +2,72 [+1,56; +3,91] |
| 4 | MMMM | 31 | 2,96 | 5,01 | +2,04 [+1,32; +2,81] |

Label diberi tanda "kurang yakin" jika selisih cosine dengan profil terbaik lain di bawah 0,1. Nilai 0,1 ditetapkan sebelum
test dijalankan dan didukung data valid. Hasil model fine-tuned pada test:

| Pembicara | Label benar | Diberi tanda | Label salah yang tertangkap | Benar jika tidak ditandai |
|---|---|---|---|---|
| 2 | 97,3% | 20,3% | 100% | 100% |
| 3 | 92,5% | 32,7% | 89,5% | 98,8% |
| 4 | 60,9% | 62,5% | 86,3% | 85,7% |

Pembicara dipakai ulang di banyak kelompok, jadi CI terlalu sempit. Valid hanya punya 4 perempuan. Tabel lengkap:
`data/bench/valid.md` dan `data/bench/test.md`.

## E10. Benchmark rekaman sendiri, 8 orang
Empat anggota tim (P1–P4) dan empat peserta tambahan (P5–P8, identitas disamarkan): 4 perempuan dan 4 laki-laki. Tiap orang
punya 4 rekaman: satu untuk profil suara, tiga dipotong menjadi segmen 5 detik untuk campuran. Campuran dibuat secara
digital (`sepid2/team_mix.py`) dan hanya dipakai untuk pengujian. SI-SNRi:

| Pembicara | Kombinasi | Campuran | Pretrained | Fine-tuned | Selisih (CI 95%) |
|---|---|---|---|---|---|
| 2 | FF | 60 | 7,50 | 9,43 | +1,94 [+0,29; +3,53] |
| 2 | FM | 60 | 14,67 | 17,31 | +2,64 [+1,84; +3,55] |
| 2 | MM | 60 | 12,51 | 14,79 | +2,28 [+0,96; +3,62] |
| 3 | FFF | 50 | 4,07 | 5,86 | +1,79 [+1,55; +2,11] |
| 3 | FFM | 50 | 9,68 | 12,16 | +2,49 [+1,81; +3,16] |
| 3 | FMM | 50 | 12,72 | 15,10 | +2,38 [+1,72; +3,10] |
| 3 | MMM | 50 | 9,40 | 11,55 | +2,14 [+1,08; +3,40] |
| 4 | FFFF | 40 | 1,44 | 1,74 | +0,29 (satu susunan orang, tanpa CI) |
| 4 | FFFM | 40 | 3,25 | 4,44 | +1,19 [+0,85; +1,58] |
| 4 | FFMM | 40 | 3,70 | 5,32 | +1,62 [+1,21; +2,06] |
| 4 | FMMM | 40 | 3,92 | 5,03 | +1,11 [+0,82; +1,55] |
| 4 | MMMM | 40 | 3,39 | 4,37 | +0,98 (satu susunan orang, tanpa CI) |

| Pembicara | Label benar, pretrained | Label benar, fine-tuned | Diberi tanda | Salah yang tertangkap | Benar jika tidak ditandai |
|---|---|---|---|---|---|
| 2 | 94,7% | 95,6% | 23,3% | 100% | 100% |
| 3 | 85,8% | 89,8% | 42,0% | 96,7% | 99,4% |
| 4 | 55,2% | 65,4% | 66,9% | 85,9% | 85,3% |

Tiga kolom terakhir untuk model fine-tuned. P5 + P6, yang suaranya paling mirip, naik dari 8,8 ke 12,4 dB (12 campuran).
Pasangan tersulit adalah P3 + P5: 5,6 dB sebelum dan 4,8 dB sesudah fine-tuning (9 campuran). Hanya ada 8 orang dan rekaman
dipakai ulang di banyak campuran, jadi angka ini petunjuk awal. Tabel lengkap: `data/bench/team.md`.

## E11. Model khusus 4 pembicara (ft4)
Pembanding: cara bertahap 2+2 dengan ft2b, yang dipakai di E9 dan E10. ft4 dipilih dengan data valid (5,51 → 8,32 dB), lalu
test dan rekaman sendiri dijalankan satu kali. Campurannya sama dengan E9 dan E10. SI-SNRi:

| Data | Kombinasi | Campuran | Bertahap 2+2 | ft4 | Selisih (CI 95%) |
|---|---|---|---|---|---|
| IndoMix test | FFFF | 34 | 3,88 | 6,26 | +2,38 [+1,52; +3,18] |
| IndoMix test | FFFM | 28 | 5,28 | 9,79 | +4,51 [+3,67; +5,37] |
| IndoMix test | FFMM | 32 | 6,51 | 10,03 | +3,52 [+2,59; +4,49] |
| IndoMix test | FMMM | 29 | 5,82 | 9,95 | +4,13 [+3,01; +5,25] |
| IndoMix test | MMMM | 31 | 5,01 | 8,55 | +3,55 [+2,43; +4,71] |
| Rekaman sendiri | FFFF | 40 | 1,74 | 2,55 | +0,81 (satu susunan orang, tanpa CI) |
| Rekaman sendiri | FFFM | 40 | 4,44 | 6,29 | +1,85 [+1,34; +2,35] |
| Rekaman sendiri | FFMM | 40 | 5,32 | 7,51 | +2,19 [+1,32; +3,05] |
| Rekaman sendiri | FMMM | 40 | 5,03 | 8,45 | +3,42 [+2,72; +4,06] |
| Rekaman sendiri | MMMM | 40 | 4,37 | 7,19 | +2,81 (satu susunan orang, tanpa CI) |

| Data | Cara | Rata-rata SI-SNRi | Label benar | Diberi tanda | Salah yang tertangkap | Benar jika tidak ditandai |
|---|---|---|---|---|---|---|
| IndoMix test | Bertahap 2+2 | 5,27 | 60,9% | 62,5% | 86,3% | 85,7% |
| IndoMix test | ft4 | 8,84 | 72,9% | 58,1% | 93,4% | 95,7% |
| Rekaman sendiri | Bertahap 2+2 | 4,18 | 65,4% | 66,9% | 85,9% | 85,3% |
| Rekaman sendiri | ft4 | 6,40 | 68,9% | 66,6% | 83,1% | 84,3% |

Pada rekaman sendiri pemisahannya membaik, tetapi labelnya hanya naik sedikit dan tanda "kurang yakin" tidak menjadi lebih
andal. Empat perempuan bersamaan masih sulit (2,55 dB).

## Batasan yang berlaku untuk semua hasil
- Rekaman sendiri hanya memuat 4 pembicara (1 perempuan) pada E1–E7, dan 8 pembicara pada E10–E11. Tiap orang direkam terpisah
  lalu dicampur secara digital.
- Campuran memakai ulang potongan rekaman yang sama, jadi CI terlalu optimis.
- SepFormer bekerja pada 8 kHz, sedangkan acuan rekaman tim 16 kHz: isi di atas 4 kHz dihitung sebagai kesalahan.
- Pencocokan label pada E4 dan E6 dipaksa satu-ke-satu tanpa penolakan suara asing.
- Uji dengar (MOS) sudah disiapkan, tetapi belum dilakukan.
