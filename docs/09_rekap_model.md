# 09. Rekap semua model

Halaman ini merangkum tiap metode dan model yang pernah dicoba, hasilnya, dan statusnya sekarang. Tabel lengkap ada di
[05 Hasil eksperimen](05_hasil_eksperimen.md).

## Yang dipakai aplikasi sekarang
Pilihan **Fine-tuned (IndoMix)** di `app.py` adalah pilihan bawaan. Modelnya mengikuti jumlah orang:

| Jumlah orang | Model | SI-SNRi IndoMix test | SI-SNRi rekaman sendiri, 8 orang | Label benar, rekaman sendiri | Label benar jika tidak ditandai "kurang yakin" |
|---|---|---|---|---|---|
| 2 | ft2b | 15,56 dB | 13,84 dB | 95,6% | 100% |
| 3 | ft3 | 12,60 dB | 11,17 dB | 89,8% | 99,4% |
| 4 | ft4 | 8,84 dB | 6,40 dB | 68,9% | 84,3% |

Angka berasal dari benchmark seimbang gender (E9–E11). Hasil untuk 2 dan 3 orang jauh lebih andal daripada untuk 4 orang.

## Dari pretrained ke model sekarang
SI-SNRi rata-rata pada benchmark yang sama. "Pretrained" adalah SepFormer berbahasa Inggris tanpa latihan tambahan; untuk
4 orang, model 2 pembicara dijalankan bertahap 2+2.

| Orang | Data | Campuran | Pretrained | Fine-tuned, 2+2 untuk 4 orang | ft4 | Label benar, pretrained → sekarang |
|---|---|---|---|---|---|---|
| 2 | IndoMix test | 165 | 9,34 | **15,56** | | 90,3% → 97,3% |
| 3 | IndoMix test | 169 | 6,59 | **12,60** | | 76,1% → 92,5% |
| 4 | IndoMix test | 154 | 3,03 | 5,27 | **8,84** | 49,7% → 72,9% |
| 2 | Rekaman sendiri | 180 | 11,56 | **13,84** | | 94,7% → 95,6% |
| 3 | Rekaman sendiri | 200 | 8,97 | **11,17** | | 85,8% → 89,8% |
| 4 | Rekaman sendiri | 200 | 3,14 | 4,18 | **6,40** | 55,2% → 68,9% |

## Metode DSP (v1)

| Metode | Cara kerja | Hasil 4 pembicara (SDRi) | Status |
|---|---|---|---|
| NMF buta + MFCC | Memecah spektrogram menjadi komponen, lalu mengelompokkan menurut warna suara | 0,80 dB | Pembanding |
| NMF terawasi | Sama, tetapi mengenal suara tiap orang lebih dulu | 1,38 dB | Pembanding |
| SepID v1 | CEEMDAN-Kurtosis + NMF + Envelope Swap | 0,76 dB | Tidak dipakai: tidak lebih baik dari NMF biasa |

Penjelasan: [02 Metode v1](02_metode_v1_dsp.md) dan [03 Alasan migrasi](03_alasan_migrasi.md).

## Model neural

| Model | Penjelasan | Dilatih dari | Hasil utama | Status |
|---|---|---|---|---|
| `sepformer-wsj02mix` | SepFormer pretrained untuk 2 pembicara, bahasa Inggris | | Titik awal | Pilihan "Pretrained" di aplikasi |
| `sepformer-wsj03mix` | SepFormer pretrained untuk 3 pembicara, bahasa Inggris | | Titik awal | Pilihan "Pretrained" di aplikasi |
| ft2 | Percobaan pertama dengan campuran bahasa Indonesia; sesi terputus setelah 1 epoch | `sepformer-wsj02mix` | Validasi 5,97 → 12,26 dB | Dilanjutkan menjadi ft2b |
| **ft2b** | Lanjutan ft2 | ft2 | IndoMix test 8,91 → 15,11 dB | **Dipakai untuk 2 orang** |
| ft2aug | ft2b dilatih lagi dengan gema dan bising buatan | ft2b | Lebih baik pada data bergema (8,84 → 10,42 dB), tidak pada rekaman tim (12,54 → 12,06 dB) | Tidak dipakai |
| **ft3** | Model 3 pembicara dengan campuran bahasa Indonesia | `sepformer-wsj03mix` | IndoMix test 7,10 → 12,90 dB | **Dipakai untuk 3 orang** |
| ft2b bertahap 2+2 | Campuran dibagi dua, lalu tiap bagian dibagi dua lagi | ft2b | 5,27 dB (IndoMix test), 4,18 dB (rekaman sendiri) | Diganti ft4; tersedia lewat `bisect=True` |
| **ft4** | ft3 ditambah satu keluaran suara, lalu dilatih dengan campuran 4 orang yang seimbang gender | ft3 | 8,84 dB (IndoMix test), 6,40 dB (rekaman sendiri) | **Dipakai untuk 4 orang** |
| `spkrec-ecapa-voxceleb` | ECAPA-TDNN: mengubah suara menjadi profil untuk menentukan nama | Tidak dilatih ulang | Label benar, lihat tabel di atas | Dipakai untuk semua |

Angka test ft2b dan ft3 di tabel ini berasal dari data uji pertama (E5), jadi sedikit berbeda dari benchmark seimbang di atas.

## Riwayat fine-tuning
SI-SNRi validasi (dB) setelah tiap epoch. Tiap run memakai data validasi yang berbeda, jadi bandingkan dalam satu baris saja.

| Run | Learning rate | Lama | Awal | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|---|
| ft2 | 2e-5 | terputus | 5,97 | 12,26 | | | | | |
| ft2b | 2e-5 | 8,8 jam | 12,26 | 12,79 | 12,93 | 13,28 | 13,33 | 13,44 | **13,47** |
| ft2aug | 2e-5 | 5,8 jam | 7,77 | 9,12 | 9,18 | 9,30 | **9,37** | | |
| ft3 | 2e-5 | 7,8 jam | 4,45 | 10,25 | 10,77 | 10,90 | 11,02 | 11,09 | **11,19** |
| ft4 | 5e-5 | 5,8 jam | 3,97 | 6,87 | 7,01 | 7,69 | **7,77** | 7,75 | |

Tebal = epoch yang dipakai. Riwayat lengkap, termasuk loss dan hasil per gender, ada di
[`pretrained_models/finetuned/`](../pretrained_models/finetuned/) (`summary_*.json`). Notebook Kaggle ada di
[`data/external/kaggle_upload/`](../data/external/kaggle_upload/).

## File bobot
Bobot tidak ada di repo. Minta ke tim, lalu taruh di `pretrained_models/finetuned/` tanpa mengubah namanya.

| File | Untuk | Ukuran | SHA-256 |
|---|---|---|---|
| `ft2b_best.ckpt` | 2 orang | 113 MB | `1826e2686614275ff2ef22a84d8ce8d106240256862d055ee62d9617bc8fed13` |
| `ft3_best.ckpt` | 3 orang | 113 MB | `ecb756f1175b724bdcc3e4c2fde0cd8188607d1db3c15555f43410dcc56219e6` |
| `ft4_best.ckpt` | 4 orang | 114 MB | `e6d692af6d270844f092208e2e7ee4b2dbe429e7c07d4e3db5b6683920109953` |

Cek di PowerShell: `Get-FileHash pretrained_models\finetuned\ft4_best.ckpt`. Model dasar dan ECAPA diunduh otomatis saat
pertama kali dipakai.

## Kelemahan yang diketahui
- Empat perempuan bersamaan: 2,55 dB pada rekaman sendiri.
- Suara yang mirip bisa tertukar. Aplikasi memberi tanda "kurang yakin", tetapi pada 4 orang tanda itu tidak menangkap semua kesalahan.
- Jumlah orang harus diisi sendiri; sistem belum menebaknya.
- Angka rekaman sendiri berasal dari suara yang direkam terpisah lalu dicampur secara digital. Percakapan sungguhan baru diuji
  pada dua sesi (E8).
