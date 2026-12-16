# 01. Riwayat proyek

Linimasa disusun dari riwayat git, slide, tanggal file, dan catatan sesi kerja.

## Checkpoint
Pekerjaan 10–15 Desember dilakukan sebelum folder ini memakai git. Karena itu checkpoint 1–5 dibuat belakangan, pada
15 Desember: tiap checkpoint menambahkan satu bagian proyek sesuai urutan pengerjaannya, dengan isi file versi terakhir.
Tanggal commit bukan tanggal pengerjaan.

| Tag | Isi |
|---|---|
| `checkpoint-0-prd-september` | Versi September apa adanya: PRD v1.0, NMF, ConvTasNet |
| `checkpoint-1-dsp-v1` | Pipeline DSP murni, evaluasi satu target, dan hasilnya |
| `checkpoint-2-migrasi-v2` | SepFormer + ECAPA dan perbandingan dengan v1 pada 4 pembicara |
| `checkpoint-3-finetune-indomix` | IndoMix, fine-tuning ft2b, ft2aug, ft3, dan hasil 2 dan 3 pembicara |
| `checkpoint-4-aplikasi-uji` | Aplikasi Gradio dan uji rekaman asli |
| `checkpoint-5-dokumentasi` | Dokumentasi lengkap |
| `checkpoint-6-benchmark` | Benchmark seimbang gender, uji rekaman 8 orang, tanda "kurang yakin", dan persiapan model 4 pembicara |
| `checkpoint-7-model-4-pembicara` | Model khusus 4 pembicara (ft4) sebagai model bawaan, dan hasil ujinya |

Melihat satu checkpoint: `git checkout checkpoint-1-dsp-v1`. Kembali: `git checkout master`.

## Linimasa
| Tanggal (2026) | Kejadian | Akibat |
|---|---|---|
| 17–18 Sep | PRD v1.0 dan kerangka kode pertama di repo ini ([arsip PRD](arsip/PRD_SepID_v1.0_2026-09-17.md)). Fokusnya 2 pembicara; rencananya NMF dibandingkan dengan ConvTasNet pretrained | Kerangka awal, protokol belum dibekukan |
| Presentasi Pertemuan 8 | Arah berubah menjadi **DSP murni tanpa AI**: CEEMDAN-Kurtosis → STFT → NMF → Envelope Swap → L2. Skenario: 1 pembicara perempuan dan 3 laki-laki | Novelty yang diajukan: gabungan teknik dari domain getaran mesin dan ICA |
| 10 Des | Audit data. Campuran notebook terpotong (12 detik suara target hilang), clipping 14 sampel, SIR target −8,4 dB tanpa disengaja, dan hanya ada 1 campuran | Persiapan data dan evaluasi dibuat ulang dengan batas bawah dan batas atas |
| 10 Des | Pipeline v1 lengkap diuji untuk satu target (18 campuran) | SepID tidak mengungguli NMF biasa |
| 10 Des | Tujuan diperluas: **semua** pembicara harus terpisah, bukan hanya satu target | Dibuat evaluasi "party" 4 pembicara |
| 10 Des | v1 versi buta diuji pada party | SDRi hanya +0,36 dB; Envelope Swap tidak menukar satu bin pun |
| 12 Des | 12 rekaman baru; data dibagi **per sesi**, bukan 70/30 per file | Angka NMF terawasi turun dari +2,58 ke +1,38 dB, lebih jujur |
| 12 Des | Uji awal SepFormer + ECAPA, lalu **rencana v2 disetujui** | Migrasi dimulai |
| 12 Des | Paket `sepid2/` selesai dan diukur dengan evaluasi yang sama | SDRi +3,46 dB tanpa fine-tuning |
| 12–13 Des | IndoMix dibuat dari Common Voice Indonesia; fine-tune 2 pembicara (ft2 → ft2b) | Uji IndoMix 8,91 → 15,11 dB; party 4 orang 3,46 → 5,06 dB SDRi |
| 13 Des | Fine-tune dengan augmentasi ruangan (ft2aug) | Tidak membantu di rekaman party; tidak dipakai |
| 13–14 Des | Fine-tune 3 pembicara (ft3) | Uji IndoMix 7,10 → 12,90 dB; party 3 orang +0,90 dB |
| 14–15 Des | Aplikasi uji Gradio dan dua sesi rekaman asli | Semua label benar; dua suara perempuan yang mirip masih sulit dipisahkan |
| 15–16 Des | Benchmark seimbang gender dan uji rekaman 8 orang | Fine-tuning membantu di semua kombinasi; 4 pembicara masih lemah (label benar 65%) |
| 16 Des | Fine-tune model khusus 4 pembicara (ft4) | Uji IndoMix 5,27 → 8,84 dB; rekaman sendiri 4,18 → 6,40 dB; menjadi model bawaan |

## Masalah yang ditemukan dan diperbaiki

| Masalah | Akar penyebab | Perbaikan |
|---|---|---|
| Detektor suara menghitung hening digital sebagai ucapan | Ambang hanya relatif terhadap bagian paling keras | Ditambah batas mutlak −60 dBFS |
| Potongan jeda diperkuat menjadi bising saat SIR diatur | Potongan penyela boleh berisi hening | Potongan wajib minimal 50% ucapan |
| Angka v1 terlalu optimis | Data latih dan uji berasal dari rekaman yang sama | Pembagian per sesi |
| Suara hasil terdengar statis dan keras | SepFormer dilatih dengan SI-SNR, jadi skala keluarannya sembarang; 5–36% sampel terpotong saat disimpan | Tiap suara diproyeksikan kembali ke level campuran |
| Aplikasi macet di Brave setelah merekam, dan rekaman memudar | Gradio memanggil `getChannelData()` per sampel; di Brave tiap panggilan mahal dan mengubah data | Hasil panggilan disimpan sekali |
| Run Kaggle 4 pembicara macet 9 jam tanpa log | Kemungkinan besar proses paralel (fork setelah memuat PyTorch) saling mengunci; tidak direproduksi | Kelas suara dihitung lebih dulu di notebook v2; kode memakai `spawn` |
| Rekaman tampil 0 detik | Gradio mengunggah file dua kali; di Windows unggahan kedua menimpa file yang sedang dimuat | Unggahan ganda diabaikan |
