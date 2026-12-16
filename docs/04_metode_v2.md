# 04. Metode SepID v2: Separate-then-Select

## Arsitektur
```
rekaman 1 mikrofon → SepFormer (8 kHz) → N suara terpisah → ECAPA-TDNN → cocokkan dengan profil terdaftar → label
```

| Komponen | Pilihan | Kode |
|---|---|---|
| Pemisahan 2 pembicara | `speechbrain/sepformer-wsj02mix`, fine-tuned (ft2b) | `sepid2/separate.py` |
| Pemisahan 3 pembicara | `speechbrain/sepformer-wsj03mix`, fine-tuned (ft3) | `sepid2/separate.py` |
| Pemisahan 4 pembicara | ft3 diperluas dari 3 ke 4 keluaran, lalu fine-tuned (ft4). Pembanding: bertahap 2+2 dengan model 2 pembicara | `sepid2/separate.py` |
| Profil suara | `speechbrain/spkrec-ecapa-voxceleb` dari rekaman pendaftaran | `sepid2/speakers.py` |
| Pencocokan | Satu-ke-satu dengan total cosine terbesar; di bawah 0,3 dianggap tidak dikenal | `sepid2/speakers.py` |

- Jumlah pembicara harus diisi pengguna; sistem belum menebaknya.
- Ambang 0,3 adalah nilai awal dan belum disetel pada data terpisah.
- Keluaran SepFormer tidak punya skala tetap karena dilatih dengan SI-SNR. Tiap suara diproyeksikan ke campuran agar
  kembali ke level aslinya.

## IndoMix: data latih berbahasa Indonesia
- Sumber: Common Voice 22.0 Indonesia (CC0), lewat mirror `fsicoli/common_voice_22_0`: 12.130 klip, 458 pembicara.
- Campuran sintetis 8 kHz dari pembicara dan kalimat yang berbeda; level tiap suara acak antara −33 dan −25 dBFS.
- Pembicara dibagi 80/10/10 per gender, sehingga suara uji tidak pernah muncul saat latihan.

| IndoMix 2 pembicara | Latih | Validasi | Uji |
|---|---|---|---|
| Campuran | 17.013 | 879 | 813 |
| Pembicara | 368 | 45 | 45 |

Data uji 3 pembicara berisi 728 campuran. Kode: `sepid2/cv_mirror.py`, `sepid2/indomix.py`.

## Fine-tuning
Kode: `sepid2/finetune.py`. Dijalankan di Kaggle (GPU T4).

| Pengaturan | Nilai |
|---|---|
| Loss | SI-SNR dengan *permutation invariant training* |
| Optimizer | Adam, learning rate 2e-5, gradient clipping 5 |
| Batch / potongan | 2 / 4 detik |
| Presisi | fp16 (loss dihitung di fp32) |
| Pemilihan model | SI-SNRi validasi tertinggi (maksimal 300 campuran) |

| Run | Mulai dari | Data | Lama |
|---|---|---|---|
| ft2 | wsj02mix pretrained | IndoMix 2 pembicara | 1 epoch, sesi terputus |
| ft2b | ft2 | IndoMix 2 pembicara | 6 epoch, 8,8 jam |
| ft2aug | ft2b | 2 pembicara + gema (RT60 0,2–0,8 s) + bising (SNR 5–25 dB), masing-masing pada 80% contoh | 4 epoch, 5,8 jam |
| ft3 | wsj03mix pretrained | IndoMix 3 pembicara | 6 epoch, 7,8 jam |
| ft4 | ft3, lapisan keluaran diperluas | Campuran 4 pembicara seimbang gender (sekitar 15.900), learning rate 5e-5 | 5 epoch, 5,8 jam; epoch 4 dipakai |

Epoch terakhir ft2b, ft2aug, ft3, dan ft4 berhenti di tengah karena batas waktu.

## Aplikasi uji
`app.py` (Gradio) dipakai untuk mencoba rekaman asli: daftarkan suara, rekam atau unggah campuran, pisahkan, dengarkan,
lalu beri koreksi label. Batas rekaman 40 detik, karena campuran 4 orang sepanjang itu memakai RAM sekitar 5 GB.
