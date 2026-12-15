# Protokol Rekaman Korpus SepID-ID v2

Bagian dari [PLAN.md](PLAN.md) Fase 1. Ikuti persis agar data bisa dipakai untuk paper.

## Sebelum merekam
1. Relawan menandatangani [formulir persetujuan](formulir_persetujuan.md). Tanpa formulir = tidak direkam.
2. Beri tiap relawan ID anonim `S01`, `S02`, ... Nama asli **tidak** dipakai di nama file.
3. Isi `speakers.csv` (simpan terpisah dari audio, jangan dipublikasikan bersama nama asli):

   | id | gender | rentang_umur | bahasa_daerah | model_hp |
   |---|---|---|---|---|
   | S01 | P | 18–24 | Jawa | (contoh) |

## Pengaturan HP
- Format WAV, 48 kHz (atau tertinggi yang tersedia), aplikasi perekam yang sama untuk semua orang.
- Mode pesawat (tidak ada notifikasi/telepon masuk).
- Jangan tutup lubang mikrofon. Matikan noise reduction aplikasi jika ada opsinya.
- Cek level: suara keras tidak boleh mentok (clipping).

## Ruangan
- Utama: ruang tenang (kelas/ruang rapat kosong), AC boleh menyala tapi catat.
- Opsional: satu sesi di ruang ramai (kantin) untuk uji ketahanan — catat di `sessions.csv`.

## Bagian A — Rekaman solo (per relawan, ±4 menit)
| File | Isi | Durasi |
|---|---|---|
| `S01 solo.wav` | 1,5 menit membaca teks formal (berita/artikel) + 1,5 menit bicara bebas (cerita pengalaman) | ±3 menit |
| `S01 enroll.wav` | Contoh suara untuk "daftar suara". **Hari/sesi berbeda** dari solo. Bicara bebas | 30 detik |

HP dipegang/diletakkan 15–20 cm dari mulut. Satu orang per ruangan (tidak ada suara lain).

## Bagian B — Sesi tumpang tindih sungguhan (inti novelty C1)
Grup 2, 3, dan 4 orang. Variasikan kombinasi gender: P–L, L–L, P–P, campur.

- Tiap orang: HP sendiri di saku baju/dipegang **10–15 cm dari mulut** → `S01 dekat sesi 1.wav` (referensi).
- Satu HP di **tengah meja**, ±1 m dari semua orang → `meja sesi 1.wav` (campuran yang akan dipisahkan).
- **Tepuk tangan sekali di awal dan akhir** (semua HP merekam) → dipakai untuk menyinkronkan file.
- Skenario ±3 menit per sesi: diskusi santai/debat ringan, boleh saling memotong pembicaraan.
- Catat di `sessions.csv`: `sesi, peserta (ID), ruangan, jarak_meja_m, catatan`.

Target minimum: 12 relawan × Bagian A, + ≥8 sesi Bagian B (2×2 orang, 3×3 orang, 3×4 orang).

## Penamaan file (wajib, dibaca otomatis oleh `prepare_data.py`)
| Pola | Arti |
|---|---|
| `<ID> solo.wav` | Rekaman solo |
| `<ID> enroll.wav` | Contoh suara pendaftaran |
| `<ID> dekat sesi <N>.wav` | Mic dekat mulut di sesi tumpang tindih N |
| `meja sesi <N>.wav` | Mic tengah meja di sesi N |

Simpan di `data/raw_v2/`. File mentah tidak pernah diedit; pembersihan dilakukan skrip.

## Pemeriksaan setelah merekam (hari yang sama)
- Dengarkan 10 detik awal tiap file: ada suara, tidak pecah, nama file benar.
- Tepukan terdengar di semua file sesi B.
- Kirim ke folder bersama, lalu jalankan skrip validasi (akan disediakan).
