# Fine-tune SepFormer di Kaggle (IndoMix)

Bagian dari [PLAN.md](PLAN.md) Fase 2. Kode: `sepid2/indomix.py` (buat data), `sepid2/finetune.py` (latih/evaluasi).

## 1. Sumber data: Common Voice 22.0 Indonesia (mirror CC0)
Per Desember 2026, rilis Common Voice per bahasa (termasuk Indonesia v23/v24) tidak lagi tersedia di
Mozilla Data Collective (halaman 404), dan repo resmi `mozilla-foundation/*` di Hugging Face sudah dikosongkan.
Kita memakai mirror CC0 `huggingface.co/datasets/fsicoli/common_voice_22_0` (konfigurasi `id`), yang
diverifikasi 2026-12-12:
- kolom TSV asli CV (`client_id, path, sentence_id, sentence, ..., gender`);
- audio hanya tersedia untuk split train/dev/test, jadi daftar klipnya `available.tsv` = train+dev+test:
  **12.130 klip tervalidasi, 458 pembicara**, 0 pembicara tumpang tindih antar-split CV;
- `validated.tsv` lengkap punya 461 pembicara / 30.098 klip, tapi ±18 ribu di antaranya tanpa audio di mirror.

`python -m sepid2.cv_mirror <out>` mengunduh (±390 MB) dan menyiapkan `<out>/clips/` + `<out>/available.tsv`.
Di Kaggle ini dijalankan langsung di notebook; dataset CV **tidak perlu diunggah**.
Tetap patuhi etika CV: jangan berusaha mengidentifikasi pembicara.

Baseline lokal (CPU, set kecil 9/8 campuran): SepFormer WSJ tanpa fine-tune = **SI-SNRi 6,7 dB (2 spk), 4,7 dB (3 spk)**.

## 2. Unggah kode
Di PowerShell, dari `C:\SEPID`:
```powershell
python -c "import zipfile,pathlib; f=zipfile.ZipFile('sepid-code.zip','w',zipfile.ZIP_DEFLATED); [f.write(p,p.as_posix()) for p in sorted(pathlib.Path('sepid2').glob('*.py'))]; [f.write(p) for p in ('prepare_data.py','requirements.txt')]"
```
Kaggle → *New Dataset* → unggah `sepid-code.zip` (Private), nama `sepid-code`. Setiap kode berubah: *New Version*.

## 3. Notebook Kaggle
Settings: **Accelerator = GPU T4 x1 (atau P100)**, **Internet = On** (perlu verifikasi nomor HP), tambahkan dataset `sepid-code`.

```python
# Sel 1 — lingkungan
!pip install -q speechbrain==1.1.2
import torch; print(torch.__version__, torch.cuda.is_available())   # speechbrain butuh torch >= 2.7.1
!cp -r /kaggle/input/sepid-code/* /kaggle/working/
%cd /kaggle/working
```
```python
# Sel 2 — unduh + siapkan Common Voice 22.0 Indonesia (±390 MB, 1–3 menit)
!python -m sepid2.cv_mirror /tmp/cv
```
```python
# Sel 3 — buat IndoMix 8 kHz (2 & 3 pembicara), ±6 GB di /tmp
!python -m sepid2.indomix /tmp/cv /tmp/indomix --tsv available.tsv --n-src 2 3 \
    --train 20000 --valid 1000 --test 1000
```
```python
# Sel 4 — baseline: model Inggris tanpa fine-tune, di data uji Indonesia
!python -m sepid2.finetune --eval /tmp/indomix/8k/2spk/test.csv --n-src 2
```
```python
# Sel 5 — fine-tune 2 pembicara (berhenti otomatis sebelum batas 12 jam sesi)
!python -m sepid2.finetune /tmp/indomix/8k/2spk/train.csv /tmp/indomix/8k/2spk/valid.csv \
    /kaggle/working/ft2 --n-src 2 --epochs 20 --lr 2e-5 --batch-size 2 --max-hours 10
```
```python
# Sel 6 — uji model hasil fine-tune
!python -m sepid2.finetune --eval /tmp/indomix/8k/2spk/test.csv --n-src 2 --ckpt /kaggle/working/ft2/best.ckpt
```
Ulangi sel 4–6 dengan `3spk` dan `--n-src 3` (sesi terpisah; kuota GPU Kaggle ±30 jam/minggu).

Gunakan *Save Version → Save & Run All (Commit)* agar berjalan tanpa browser terbuka.

## 4. Bawa hasil pulang
Unduh dari *Output*: `ft2/best.ckpt`, `ft2/summary.json` (riwayat SI-SNRi per epoch + per gender).
Simpan ke `C:\SEPID\pretrained_models\finetuned\indomix-2spk.ckpt`, lalu kirim `summary.json` agar
model hasil fine-tune dipasang ke `sepid2/separate.py` dan diuji ulang di rekaman SepID asli.

## 5. Run ft2aug: augmentasi ruangan (2026-12-13)
Alasan: fine-tune bersih (ft2b) sudah jenuh di IndoMix (test 15.11 dB), tapi di 2spk party tidak lebih baik
dari pretrained (−0.08 dB). Gain hanya muncul di 4spk bisection (+1.3 dB SI-SNR). Dugaan: domain gap ruangan.
- Kode: `finetune.py --augment`. RIR sintetis (RT60 0.2–0.8 s, DRR 0–12 dB, 80% contoh), noise putih
  sampai kecokelatan (SNR 5–25 dB, 80%). Target tetap reverberan; noise hanya di mix. Valid diaugmentasi dengan seed tetap.
- Dataset `sepid-code` v4: `sepid-code.zip` + `ft2b_best.ckpt.part00..11`. Potongan 9 MB karena batas
  upload browser 10 MB. Notebook menggabungnya dan cek SHA256 `1826e268…`.
- Notebook: `data/external/kaggle_upload/sepid-finetune-2spk-aug.ipynb` → Kaggle version #5 (Commit, GPU).
  Train `--max-hours 6 --init-ckpt /tmp/init_ft2b_best.ckpt --augment` ke `/kaggle/working/ft2aug`.
  Lalu eval test teraugmentasi (ft2b vs ft2aug) dan test bersih (ft2aug).
- Setelah selesai: unduh `ft2aug/best.ckpt` + `summary.json` dari Output version #5, lalu evaluasi ulang di
  party (`evaluate_party.py`, `evaluate_party2.py`) dengan `FINETUNED_CKPT` diarahkan ke file itu.

## Yang dilaporkan di paper
- SI-SNRi pretrained (Inggris) vs fine-tuned (Indonesia) di IndoMix test — per kombinasi gender (FF/FM/MM).
- Hasil yang sama di rekaman HP asli (data party SepID) → menguji generalisasi dari data baca ke rekaman nyata.

## Masalah umum
| Gejala | Penyebab / solusi |
|---|---|
| `pip` mengganti versi torch | Biarkan jika ≥ 2.7.1; jika error CUDA, restart session |
| `CUDA out of memory` | `--batch-size 1` atau `--crop-s 3` |
| Loss `nan` | Batch dilewati otomatis; jika sering, turunkan `--lr 1e-5` |
| Sel 2 gagal `HTTP 404/403` | Mirror berubah/terhapus; cek `huggingface.co/datasets/fsicoli/common_voice_22_0` |
| Sel 2 `listed clips have no audio` | Isi mirror tidak lengkap; laporkan, jangan lanjut |
| Session interaktif mati di tengah training | Isi `/kaggle/working/ft2/` tetap tersimpan (Persistence "Files only"). Jalankan Sel 1–3 lagi, lalu lanjutkan training ke folder **baru**: `... /kaggle/working/ft2b --init-ckpt /kaggle/working/ft2/last.ckpt`. Optimizer mulai dari awal, dan urutan data diacak ulang (seed+1). |
| Editor tertahan di "Draft Session Starting…" | Jangan klik file di panel Output, karena itu membuka halaman lain dan memutus editor. Cek status di View Active Events, dan jangan Stop atau Restart selama training jalan. Progres tercatat di log setiap 1000 langkah. |

### Hasil ft2aug (2026-12-13)

Checkpoint: `pretrained_models/finetuned/ft2aug_best.ckpt` (sha256 b68623f0…ddd06), ringkasan di `summary_ft2aug.json`.
Pakai lewat env `SEPID_FINETUNED_CKPT`; default `separate.py` tetap ft2b.

| | pretrained | ft2b | ft2aug |
|---|---|---|---|
| IndoMix test bersih SI-SNRi | – | 15.11 | 15.17 |
| IndoMix test augmentasi SI-SNRi | – | 8.84 | 10.42 |
| party 2spk SI-SNRi (72 pasang) | 12.62 | 12.54 | 12.06 |
| party 4spk bisection SI-SNRi | 3.14 | 4.46 | 4.24 |
| party 4spk SDRi | 3.46 | 5.06 | 4.90 |
| seleksi ECAPA 4spk | 88% | 96% | 92% |

ft2aug − ft2b di party 4spk: SI-SNR −0.23 dB [−0.61, +0.16], SDR −0.16 dB [−0.57, +0.25].
Keputusan: ft2b tetap default. Augmentasi sintetis menang di IndoMix augmentasi, tapi tidak pindah ke rekaman party.
File: `data/party/results_ft2aug.{csv,md}`, `results_2spk_ft2aug.{csv,md}`, cadangan ft2b `results*_ft2b.*`.

## 6. Run ft3: fine-tune 3 pembicara (disiapkan 2026-12-13)

- Alasan: 3spk satu-satunya jalur yang masih memakai model Inggris (wsj03mix); augmentasi tidak dipakai karena ft2aug tidak membantu di party.
- Notebook Kaggle `cikiber/sepid-finetune-3spk` (privat), file lokal `data/external/kaggle_upload/sepid-finetune-3spk.ipynb`.
- Input dataset `sepid-code` v4 (kode training sama dengan lokal). GPU T4 x2, Internet on, Persistence Files only.
- Training: `--n-src 3 --epochs 20 --lr 2e-5 --batch-size 2 --max-hours 8`, mulai dari wsj03mix pretrained, out `/kaggle/working/ft3`.
- Uji: test IndoMix 3spk bersih, pretrained vs `ft3/best.ckpt`.
- Smoke test lokal (CPU, 5 mixture, 2 step) lulus: data 3spk, training, checkpoint, eval.
- Setelah selesai: unduh `ft3/best.ckpt` + `summary.json`; buat eval party 3spk (subset 3 dari 4 pembicara) sebelum dipakai di `separate.py`.

### Hasil ft3 (2026-12-14)

Kaggle `cikiber/sepid-finetune-3spk` version 2: 6 epoch (terakhir parsial, batas 8 jam), best epoch 6, valid 11.19 dB (pretrained 4.45).
Checkpoint `pretrained_models/finetuned/ft3_best.ckpt` (sha256 ecb756f1…219e6), ringkasan `summary_ft3.json`.
`separate(mix, 3)` sekarang default ft3; override `SEPID_FINETUNED_CKPT3`, baseline `finetuned=False`.

| | pretrained | ft3 |
|---|---|---|
| IndoMix test 3spk SI-SNRi (728) | 7.10 | 12.90 |
| IndoMix test FFF | 11.73 | 7.70 |
| party 3spk SI-SNRi (48 subset) | 9.98 | 10.88 |
| party 3spk SDRi | 10.45 | 11.41 |
| seleksi ECAPA party 3spk | 100% | 100% |

ft3 − pretrained di party: SI-SNR +0.90 dB [+0.19, +1.60], SDR +0.96 dB [+0.26, +1.65] (CI optimis: rekaman dipakai ulang).
Per pembicara SI-SNRi: Bentley 10.92→11.17, Celi 11.77→13.07, Wesley 7.57→8.06, William 9.67→11.22.
Catatan: FFF (3 wanita) turun di uji IndoMix ini, tetapi hanya ada 4 wanita berlabel (maks. 4 trio). Pada benchmark seimbang
(`data/bench/test.md`, 8 wanita) FFF naik 4.90 → 10.22 dB. Party tidak punya kombinasi FFF.
Eval: `python evaluate_party2.py --n-src 3` → `data/party/results_3spk.{csv,md}`.

## 7. Run ft4: model khusus 4 pembicara (2026-12-16)

- Notebook `data/external/kaggle_upload/sepid-finetune-4spk.ipynb`, dijalankan di akun anggota tim.
- Percobaan pertama macet 9 jam saat membuat data, tanpa log. Kemungkinan besar penyebabnya `multiprocessing` fork setelah memuat
  PyTorch (tidak direproduksi). Notebook sekarang memakai kelas suara yang sudah dihitung dan mencetak progres tiap menit.
- Training: `--n-src 4 --epochs 20 --lr 5e-5 --batch-size 2 --max-hours 6`, mulai dari ft3 yang diperluas ke 4 keluaran.
- Hasil: 5 epoch (terakhir parsial), epoch terbaik 4, valid 3.97 → 7.77 dB pada data valid run ini.
- Checkpoint `pretrained_models/finetuned/ft4_best.ckpt` (sha256 e6d692af…09953), ringkasan `summary_ft4.json`.
- `separate(mix, 4)` sekarang default ft4; override `SEPID_FINETUNED_CKPT4`, cara lama `bisect=True`.
- Eval: `python -m sepid2.benchmark eval data/external/bench test --name ft4 --n-src 4`; cara lama: tambahkan `--bisect`.
  Hasil lengkap: E11 di `docs/05_hasil_eksperimen.md`.
