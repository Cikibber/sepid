# 03. Alasan migrasi dari DSP murni ke SepID v2

**Ringkasan:** pipeline DSP diuji dengan pembanding dan batas yang jelas. Tahap yang menjadi novelty tidak memberi
peningkatan, dan penyebabnya bersifat mendasar, bukan soal parameter. Model neural yang sudah jadi langsung lebih baik
pada data dan metrik yang sama. Karena itu v2 memakai model neural, dan v1 menjadi pembanding dengan hasil negatif yang
terjelaskan.

## Bukti 1: tahap novelty tidak menambah apa pun
Satu target, 36 campuran, dibandingkan dengan NMF terawasi (bootstrap per segmen target, 6 segmen):

| Tahap yang ditambahkan | Selisih SDR | CI 95% |
|---|---|---|
| CEEMDAN-Kurtosis | −0,05 dB | [−0,11; +0,01] |
| Envelope Swap | 0,00 dB | [0,00; 0,00] |
| Pipeline SepID lengkap | −0,05 dB | [−0,11; +0,01] |

Empat pembicara, 12 campuran, dibandingkan dengan NMF buta + MFCC:

| Metode | Selisih SDR | CI 95% |
|---|---|---|
| CEEMDAN + NMF + MFCC | −0,19 dB | [−0,60; +0,16] |
| NMF + envelope + Swap | −0,28 dB | [−0,80; +0,24] |
| SepID buta lengkap | −0,04 dB | [−0,60; +0,47] |

Semua interval memuat nol. Artinya tidak ada bukti peningkatan; ini bukan bukti bahwa kedua metode persis setara.

## Bukti 2: penyebabnya ada pada asumsi metode
1. **Kurtosis tidak membedakan pembicara.** Pada getaran mesin, kerusakan bersifat impulsif dan bising bersifat datar.
   Pada campuran percakapan, semua sumber adalah ucapan yang sama-sama impulsif. Rata-rata 73% IMF lolos pada campuran
   satu target dan 69% pada campuran party. Yang terbuang umumnya IMF frekuensi rendah, yang masih memuat sebagian suara.
2. **Envelope Swap memperbaiki kesalahan yang tidak terjadi di NMF.** Swap dirancang untuk ICA per frekuensi, yang urutan
   sumbernya bisa berbeda di tiap bin. Satu komponen NMF mencakup semua frekuensi sekaligus, sehingga kesalahannya berupa
   komponen utuh yang masuk ke pembicara yang salah. Pada uji, 0 dari 513 bin ditukar.
3. **Metode buta tidak punya petunjuk yang cukup.** Pengelompokan timpang, dan SI-SNR justru turun sekitar 4 dB
   dibanding campuran mentah.
4. **Suara laki-laki saling mirip.** F0 median Bentley 148–194 Hz dan Wesley 161–182 Hz, jadi saling tumpang tindih.

## Bukti 3: jarak ke batas atas masih besar
NMF terawasi mencapai +1,38 dB SDRi, sedangkan oracle mask +13,15 dB. Jadi datanya memungkinkan pemisahan yang jauh lebih
baik; yang membatasi adalah metodenya.

## Bukti 4: model neural unggul pada ukuran yang sama

| Metode (4 pembicara) | SDRi | Selisih SDR terhadap NMF buta + MFCC |
|---|---|---|
| SepID v1 | 0,76 | −0,04 dB [−0,60; +0,47] |
| SepFormer bertahap, pretrained | 3,46 | **+2,66 dB [+1,97; +3,35]** |
| SepFormer bertahap, fine-tuned | 5,06 | **+4,27 dB [+3,68; +4,85]** |

## Tujuan juga berubah
Tujuan awal adalah mengambil satu pembicara seminar. Tujuan baru adalah memisahkan **semua** orang, lalu memilih suara
yang diinginkan. Itu membutuhkan pengenalan pembicara, yang tidak ada di v1. Di v2, ECAPA melabeli 96% suara dengan benar
pada 4 pembicara dan 100% pada 3 pembicara.

## Yang dikorbankan
| Aspek | v1 (DSP) | v2 (neural) |
|---|---|---|
| Data latih | Sekitar 2–3 menit per pembicara, atau tidak ada | Ribuan campuran; pretrained dari bahasa Inggris |
| GPU | Tidak perlu | Perlu untuk fine-tuning, tidak untuk pemakaian |
| Keterjelasan | Tiap tahap bisa dijelaskan | Kotak hitam |
| Lebar pita | 16 kHz | 8 kHz: isi di atas 4 kHz hilang |
| Waktu proses | CEEMDAN sekitar 400–500 detik per 5 detik audio per core | Sekitar 26–30 detik untuk 33–37 detik audio di CPU |

## Posisi argumen "tanpa AI"
Klaim slide bahwa gabungan teknik DSP ini lebih baik **tidak terbukti** pada data kami. Pertanyaannya tetap bernilai:
"apakah teknik dari getaran mesin dan ICA bisa dipindahkan ke NMF untuk suara manusia?" Jawaban kami: tidak, dengan
alasan di Bukti 2. Kesimpulan ini berlaku untuk konfigurasi yang diuji (Kurtosis 3,5; 32 basis; 4 pembicara), bukan
untuk semua metode DSP.
