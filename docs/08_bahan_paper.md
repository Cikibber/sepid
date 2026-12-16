# 08. Bahan paper

**Judul kerja:** *Who's Talking? Target Speaker Extraction for Indonesian Multi-Talker Smartphone Recordings: Classical
DSP versus Neural Models*

Metode saat ini adalah *separate-then-select*, bukan satu model *target speaker extraction*. Judul perlu disesuaikan kalau
itu tidak berubah.

## Pertanyaan penelitian
1. Apakah CEEMDAN-Kurtosis (dari getaran mesin) dan Envelope Swap (dari ICA) memperbaiki pemisahan suara berbasis NMF?
2. Seberapa besar jarak antara DSP klasik dan model neural pada rekaman berbahasa Indonesia yang sama?
3. Apakah fine-tuning dengan campuran bahasa Indonesia membantu, dan apakah manfaatnya pindah ke rekaman HP?
4. Seberapa andal pemilihan pembicara dari contoh suara pendek?

## Klaim dan status bukti

| Klaim | Bukti | Status |
|---|---|---|
| CEEMDAN-Kurtosis dan Envelope Swap tidak memberi peningkatan pada NMF di data ini | E2, E3 | Didukung untuk konfigurasi yang diuji |
| Model neural mengungguli DSP klasik | E4 | Arahnya jelas, pembicara sedikit |
| Fine-tuning bahasa Indonesia menaikkan SI-SNRi sekitar 6 dB | E5 | Didukung di IndoMix |
| Manfaat fine-tuning pindah ke rekaman HP | E4, E6, E10 | Ada pada 8 orang (E10); tidak ada untuk 2 pembicara pada 4 orang pertama (E6) |
| Model khusus 4 pembicara lebih baik dari cara bertahap 2+2 | E11 | Didukung di IndoMix dan rekaman sendiri |
| Pemilihan suara lewat ECAPA andal | E4, E6, E8 | Awal; suara mirip masih berisiko |
| Korpus percakapan Indonesia dengan acuan per orang | belum ada | Perlu minimal 12 relawan |

Jangan menulis "pertama" atau "belum pernah ada" sebelum tinjauan pustaka lengkap dilakukan.

## Kerangka IMRaD
- **Pendahuluan:** percakapan tumpang tindih dan kurangnya evaluasi bahasa Indonesia.
- **Metode:** [02](02_metode_v1_dsp.md), [04](04_metode_v2.md), [06](06_data_dan_etika.md).
- **Hasil:** tabel E1–E11 dari [05](05_hasil_eksperimen.md).
- **Pembahasan:** kenapa teknik v1 gagal ([03](03_alasan_migrasi.md)), selisih antara IndoMix dan rekaman tim, suara sejenis.
- **Keterbatasan:** bagian akhir [05](05_hasil_eksperimen.md).

## Yang masih kurang sebelum dikirim
1. Relawan (minimal 12, gender seimbang) dan percakapan tumpang tindih sungguhan dengan acuan per orang.
2. Uji suara sejenis, terutama perempuan dengan perempuan, dengan jumlah campuran memadai.
3. Pengaruh panjang contoh suara (3, 5, 10, 30 detik) dan uji penolakan suara asing.
4. Uji dengar (MOS), PESQ/STOI, dan tingkat kesalahan transkripsi (WER).
5. Tinjauan pustaka terstruktur dan izin etik.

## Pustaka inti
Daftar ini belum dicek ke sumber aslinya. **Periksa tiap entri sebelum disitasi.**
- Subakan dkk., "Attention Is All You Need in Speech Separation", ICASSP 2021 (SepFormer).
- Desplanques dkk., "ECAPA-TDNN", Interspeech 2020.
- Luo dan Mesgarani, "Conv-TasNet", IEEE/ACM TASLP 2019.
- Kolbæk dkk., "Multitalker Speech Separation with Utterance-Level Permutation Invariant Training", IEEE/ACM TASLP 2017.
- Le Roux dkk., "SDR – Half-baked or Well Done?", ICASSP 2019 (SI-SDR).
- Vincent, Gribonval, Févotte, "Performance Measurement in Blind Audio Source Separation", IEEE TASLP 2006.
- Lee dan Seung, "Algorithms for Non-negative Matrix Factorization", NIPS 2000.
- Torres dkk., "A Complete Ensemble Empirical Mode Decomposition with Adaptive Noise", ICASSP 2011.
- Ardila dkk., "Common Voice: A Massively-Multilingual Speech Corpus", LREC 2020.
- Cosentino dkk., "LibriMix", arXiv 2020.
- Ravanelli dkk., "SpeechBrain", arXiv 2021.

Pustaka di slide Pertemuan 8 (CEEMDAN-SCBSE 2026, NMF + wavelet 2016, BSS robot 2012, FastICA DSP 2025, KMA 2000) perlu
dilengkapi dari slide aslinya.
