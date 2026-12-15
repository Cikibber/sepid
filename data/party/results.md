# Option B: blind separation of all 4 speakers

12 mixtures x 4 speakers, equal loudness (each speaker at about -4.8 dB against the other three). Mean ± std over all speaker-mixture pairs.

| method | SDR | SIR | SAR | SI-SNR | SDRi | SI-SNRi |
|---|---|---|---|---|---|---|
| mixture |  -4.65 ± 0.15 |  -4.65 ± 0.15 | 149.08 ± 0.06 |  -4.78 ± 0.15 |   0.00 ± 0.00 |   0.00 ± 0.00 |
| nmf_mfcc |  -3.86 ± 1.88 |  -1.33 ± 2.87 |   4.54 ± 2.79 |  -8.52 ± 4.88 |   0.80 ± 1.86 |  -3.74 ± 4.89 |
| ceemdan_nmf_mfcc |  -4.05 ± 1.85 |  -1.49 ± 2.90 |   4.41 ± 2.83 |  -8.93 ± 4.66 |   0.61 ± 1.85 |  -4.15 ± 4.68 |
| nmf_envelope_swap |  -4.13 ± 2.21 |  -0.93 ± 3.87 |   4.05 ± 4.12 |  -9.34 ± 4.45 |   0.52 ± 2.21 |  -4.56 ± 4.44 |
| sepid_blind |  -3.90 ± 2.32 |  -0.35 ± 4.20 |   3.92 ± 4.50 |  -9.12 ± 4.27 |   0.76 ± 2.31 |  -4.34 ± 4.26 |
| supervised_nmf |  -3.28 ± 1.49 |  -1.34 ± 1.77 |   5.05 ± 0.67 |  -4.05 ± 1.48 |   1.38 ± 1.43 |   0.73 ± 1.44 |
| sepformer3 |  -3.57 ± 10.85 |   3.42 ± 5.70 |   1.00 ± 9.81 |   1.62 ± 2.26 |   1.08 ± 10.85 |   6.40 ± 2.24 |
| sepformer_bisect |  -1.20 ± 2.70 |   1.01 ± 3.70 |   6.17 ± 1.08 |  -1.64 ± 2.66 |   3.46 ± 2.70 |   3.14 ± 2.65 |
| sepformer_bisect_ft |   0.41 ± 3.42 |   4.60 ± 4.52 |   4.51 ± 2.11 |  -0.32 ± 3.65 |   5.06 ± 3.40 |   4.46 ± 3.64 |
| oracle_irm |   8.49 ± 0.80 |  12.97 ± 1.17 |  10.65 ± 0.60 |   8.16 ± 0.81 |  13.15 ± 0.74 |  12.95 ± 0.74 |

SDRi per speaker (dB, mean over mixtures):

| method | Bentley | Celi | Wesley | William |
|---|---|---|---|---|
| nmf_mfcc |  0.41 |  1.01 |  1.66 |  0.12 |
| ceemdan_nmf_mfcc |  0.72 |  1.27 |  0.56 | -0.12 |
| nmf_envelope_swap |  0.75 |  0.26 |  1.49 | -0.42 |
| sepid_blind |  0.54 |  0.61 |  2.35 | -0.47 |
| supervised_nmf |  1.54 |  2.93 |  0.68 |  0.36 |
| sepformer3 |  4.37 |  8.27 | -15.68 |  7.36 |
| sepformer_bisect |  3.27 |  4.17 |  0.55 |  5.83 |
| sepformer_bisect_ft |  4.00 |  7.98 |  0.81 |  7.47 |
| oracle_irm | 12.96 | 13.77 | 13.31 | 12.55 |

Paired difference vs Baseline 1 (nmf_mfcc), SDR averaged over speakers, 95% bootstrap CI over mixtures:

- ceemdan_nmf_mfcc: -0.19 dB [-0.60, +0.16]
- nmf_envelope_swap: -0.28 dB [-0.80, +0.24]
- sepid_blind: -0.04 dB [-0.60, +0.47]
- supervised_nmf: +0.58 dB [+0.22, +0.92] (CI excludes 0)
- sepformer3: +0.28 dB [-0.21, +0.76]
- sepformer_bisect: +2.66 dB [+1.97, +3.35] (CI excludes 0)
- sepformer_bisect_ft: +4.27 dB [+3.68, +4.85] (CI excludes 0)
- oracle_irm: +12.35 dB [+12.01, +12.67] (CI excludes 0)

Speaker selection accuracy (ECAPA, 10 s enrollment from other sessions; label vs true owner by one-to-one SI-SNR matching; silent streams excluded; chance = 25%):

- sepformer3: all streams 32/36 = 89%; streams with SI-SNR >= 0 dB 27/29 = 93%
- sepformer_bisect: all streams 42/48 = 88%; streams with SI-SNR >= 0 dB 10/10 = 100%
- sepformer_bisect_ft: all streams 46/48 = 96%; streams with SI-SNR >= 0 dB 24/24 = 100%

Notes:
- Estimates are matched to speakers by BSS Eval's best permutation (chosen to maximise SIR); blind methods get this matching for free, bounds do not need it.
- The 12 mixtures reuse overlapping windows of the same 4 short test recordings, so they are correlated: the CI above is optimistic. Treat it as indicative, not as a significance test.
- CEEMDAN methods separate the kurtosis-filtered signal, so dropped IMFs count as error in SDR/SAR.
- L2 normalization (sepid_blind) only rescales; all metrics here are scale-invariant.
- supervised_nmf uses 32 bases per speaker learned from each speaker's own training audio (known speakers); blind methods learn 40 components from the mixture alone.
- n_silent in results.csv counts empty NMF groups (all-zero estimates), which score very low.
- sepformer3 and sepformer_bisect run pretrained English (WSJ0-mix) models; sepformer_bisect_ft runs the same 2-speaker model fine-tuned on IndoMix (Indonesian Common Voice, read speech).
- All sepformer* run at 8 kHz: everything above 4 kHz is lost and counts as error against the 16 kHz references. sepformer3 outputs 3 streams for 4 speakers, so one speaker per mixture always gets silence.
- Selection uses forced one-to-one assignment (no rejection threshold), so it is an upper bound on a deployed system that rejects low-similarity streams. Counts are correlated across the 12 mixtures.
