# SepID v2 — Rencana Kerja

Status: **disetujui** (2026-12-12). Dokumen ini sumber kebenaran untuk v2.

## Tujuan
Aplikasi "pemilih suara": rekam percakapan banyak orang → pisahkan per orang → pengguna
memilih/mendaftarkan suara target → aplikasi mengembalikan suara itu saja.
Sekaligus paper jurnal.

**Judul kerja paper:** *Who's Talking? Target Speaker Extraction for Indonesian Multi-Talker
Smartphone Recordings: Classical DSP versus Neural Models*

## Keputusan (default, bisa diubah)
| Keputusan | Pilihan |
|---|---|
| Target publikasi | Jurnal SINTA 2 (mis. RESTI, JNTETI) atau konferensi IEEE terindeks |
| Peran AI | Mesin utama aplikasi; DSP klasik (v1) jadi pembanding + mode ringan. **Konfirmasi ke dosen.** |
| Aplikasi | Prototipe Gradio dulu; web app (React + Hallmark/Astryx + FastAPI) nanti |
| Data | Minimal 12 relawan (target 20–30), seimbang gender |

## Klaim novelty
- **C1 — Korpus SepID-ID:** rekaman HP berbahasa Indonesia, referensi per pembicara, plus sesi
  tumpang tindih sungguhan (HP tengah meja + HP dekat mulut tiap orang).
- **C2 — Benchmark:** DSP klasik vs pemisahan neural vs TSE neural pada data yang sama, termasuk
  hasil negatif CEEMDAN-Kurtosis + Envelope Swap (dari v1).
- **C3 — Separate-then-Select:** pisahkan semua suara, cocokkan tiap aliran ke profil suara
  terdaftar (embedding ECAPA), tolak suara tak dikenal. Analisis panjang enrollment & kasus M–M.

## Fase
| Fase | Isi | Status |
|---|---|---|
| 0 Persiapan | Etika & formulir persetujuan, protokol rekaman, tinjauan pustaka, kunci klaim | berjalan |
| 1 Korpus v2 | Rekam ≥12 relawan ([protokol](protokol_rekaman.md)); IndoMix sintetis (Common Voice ID, cek lisensi) | menunggu relawan |
| 2 Metode | SepFormer pretrained + ECAPA (`sepid2/`, selesai); IndoMix (`sepid2/indomix.py`) + fine-tune Kaggle ([panduan](kaggle_finetune.md)); opsional TSE WeSep | IndoMix siap, menunggu data CV |
| 3 Evaluasi | SI-SNRi/SDRi, PESQ/STOI, WER (Whisper ID), akurasi pemilihan, RTF CPU; variasi enrollment 3/5/10/30 s, 2/3/4 pembicara, F–M vs M–M | — |
| 4 Aplikasi | Gradio: rekam/unggah → daftar suara → pisah → pilih → unduh | ditunda (prioritas: model bagus dulu) |
| 5 Paper | IMRaD, rilis dataset + kode | — |

## Struktur kode
- Root (`prepare_data.py`, `make_mix*.py`, `evaluate*.py`, `nmf_baseline.py`, ...): v1 = baseline DSP klasik. Tetap dipakai, tidak dipindah selama eksperimen berjalan.
- `sepid2/`: modul v2 (neural separation, enrollment, seleksi, app).
- Data split v1 sekarang per sesi (`data/clean_16k/<speaker>/<session>.wav`), sesi audiens tertinggi = uji.

## Risiko utama
| Risiko | Mitigasi |
|---|---|
| Relawan + persetujuan etika | Mulai 12 orang; template di [formulir_persetujuan.md](formulir_persetujuan.md) |
| Tanpa GPU NVIDIA | Inferensi CPU; fine-tune di Colab/Kaggle |
| Model TSE pretrained tidak tersedia | C3 tidak butuh TSE |
| SepFormer pretrained 8 kHz | Laporkan terbuka; resample |
| Klaim bertabrakan dengan karya multibahasa baru | Tinjauan pustaka Fase 0 |
