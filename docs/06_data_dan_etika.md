# 06. Data dan etika

## Rekaman tim
16 rekaman dari 4 pembicara, 48 kHz stereo, **satu orang per rekaman**.

| Pembicara | Gender | Rekaman | Total | SNR perkiraan | F0 median | Sesi uji |
|---|---|---|---|---|---|---|
| Bentley | L | 4 | 201 s | 27–38 dB | 148–194 Hz | aud2 |
| Celi | P | 4 | 211 s | 23–31 dB | 221–254 Hz | aud3 |
| Wesley | L | 4 | 205 s | 31–35 dB | 161–182 Hz | aud3 |
| William | L | 4 | 203 s | 28–34 dB | 117–132 Hz | aud3 |

- Satu sesi utuh per orang disimpan sebagai data uji; sisanya untuk melatih NMF dan mendaftarkan suara.
- **Campuran satu target:** 36 campuran 5 detik: 6 segmen target × 2 posisi penyela × 3 tingkat SIR.
- **Campuran party:** 12 campuran 5 detik, empat suara sama keras (masing-masing sekitar −4,8 dB terhadap tiga lainnya).
- Detail tiap rekaman: `data/clean_16k/report.json`. Posisi potongan: `data/mixtures/meta.json` dan `data/party/meta.json`.

## Rekaman peserta tambahan
16 rekaman dari 4 orang di luar tim (P5–P7 perempuan, P8 laki-laki), 42–62 detik per rekaman, 48 kHz stereo, satu orang per
rekaman. Dipakai hanya untuk pengujian (E10), bukan pelatihan. Dua peserta adalah remaja.

## Data publik
Common Voice 22.0 Indonesia (CC0). Saat dicek pada 12 Desember 2026, rilis per bahasa tidak ditemukan di sumber resminya,
jadi dipakai mirror di Hugging Face. Jangan mencoba mengidentifikasi pembicaranya.

## Yang tidak dipublikasikan
| Data | Alasan |
|---|---|
| Semua rekaman dan hasil pemisahan | Suara adalah data pribadi |
| Profil suara dan sesi percakapan asli | Sama; peserta di luar tim disamarkan sebagai P5–P8 |
| Kunci uji dengar buta | Supaya penilaian tetap buta |
| Bobot model | Terlalu besar untuk git; checksum ada di [catatan Kaggle](v2/kaggle_finetune.md) |

## Untuk pengumpulan data berikutnya
Ikuti [protokol rekaman](v2/protokol_rekaman.md) dan [formulir persetujuan](v2/formulir_persetujuan.md). Persetujuan ikut
penelitian dan persetujuan publikasi rekaman adalah dua hal terpisah. Formulir saat ini hanya untuk peserta dewasa;
peserta di bawah 18 tahun membutuhkan persetujuan orang tua atau wali.
