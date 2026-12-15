# 02. Metode v1: pipeline DSP murni

## Gagasan awal
Slide Pertemuan 8 mengajukan tiga celah: (1) jarang ada riset yang menguji DSP murni tanpa AI; (2) metode DSP punya
kelemahan masing-masing; (3) CEEMDAN dengan seleksi Kurtosis baru dipakai untuk getaran mesin, belum untuk suara manusia.
Novelty yang diajukan adalah menggabungkan teknik-teknik itu dalam satu pipeline.

## Alur
```
campuran → centralization → CEEMDAN → seleksi IMF (Kurtosis > 3,5) → STFT
         → NMF → Envelope Correlation Swap → iSTFT → normalisasi L2
```

| Tahap | Fungsi | Parameter | Kode |
|---|---|---|---|
| Persiapan | Mono, 16 kHz, high-pass 80 Hz, level −26 dBFS pada bagian berbicara | | `prepare_data.py` |
| CEEMDAN + Kurtosis | Memecah sinyal menjadi IMF, lalu menyimpan IMF yang "runcing" | 50 trial; Kurtosis Pearson > 3,5 | `ceemdan_pre.py` |
| NMF terawasi | Belajar 32 basis per pembicara dari data latihnya, lalu membuat soft mask | KL-divergence, multiplicative update | `nmf_baseline.py` |
| NMF buta | Belajar 40 komponen dari campuran, lalu mengelompokkannya ke pembicara | MFCC + k-means, atau korelasi envelope | `blind_nmf.py` |
| Envelope Swap | Menukar bin frekuensi yang envelope-nya lebih cocok dengan sumber lain | bin tetangga | `envelope_swap.py` |
| L2 | Menstabilkan volume; tidak memengaruhi metrik | | `sepid_pipeline.py` |

Whitening 2D disebut di slide 3–4 tetapi tidak ada di diagram arsitektur (slide 9), jadi tidak diimplementasikan.

## Skenario pembanding
- **Baseline 1:** NMF saja.
- **Baseline 2:** CEEMDAN + NMF.
- **Ablasi:** NMF + Envelope Swap tanpa CEEMDAN.
- **Usulan:** pipeline lengkap.
- **Batas bawah:** campuran tanpa diproses. **Batas atas:** *ideal ratio mask* dari suara asli.

NMF terawasi bersifat *closed-set*: suara semua pembicara sudah dikenal sebelumnya. Metode buta tidak punya asumsi itu,
tetapi pencocokan keluaran ke pembicara diberikan gratis oleh evaluasi (permutasi terbaik).

## Metrik
- **SDR / SIR / SAR** (BSS Eval, `mir_eval`): kualitas keseluruhan / kebocoran pembicara lain / artefak proses.
- **SI-SNR:** seperti SDR, tetapi mengabaikan volume.
- **SDRi, SI-SNRi:** peningkatan terhadap campuran mentah.
