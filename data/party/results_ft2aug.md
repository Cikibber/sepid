# Option B: blind separation of all 4 speakers

12 mixtures x 4 speakers, equal loudness (each speaker at about -4.8 dB against the other three). Mean ± std over all speaker-mixture pairs.

| method | SDR | SIR | SAR | SI-SNR | SDRi | SI-SNRi |
|---|---|---|---|---|---|---|
| mixture |  -4.65 ± 0.15 |  -4.65 ± 0.15 | 149.08 ± 0.06 |  -4.78 ± 0.15 |   0.00 ± 0.00 |   0.00 ± 0.00 |
| sepformer_bisect_ft |   0.25 ± 3.86 |   4.76 ± 4.98 |   4.18 ± 2.32 |  -0.54 ± 4.22 |   4.90 ± 3.85 |   4.24 ± 4.21 |

SDRi per speaker (dB, mean over mixtures):

| method | Bentley | Celi | Wesley | William |
|---|---|---|---|---|
| sepformer_bisect_ft |  3.74 |  8.28 |  0.21 |  7.38 |

Paired difference vs Baseline 1 (nmf_mfcc), SDR averaged over speakers, 95% bootstrap CI over mixtures:

- sepformer_bisect_ft: +nan dB [+nan, +nan]

Speaker selection accuracy (ECAPA, 10 s enrollment from other sessions; label vs true owner by one-to-one SI-SNR matching; silent streams excluded; chance = 25%):

- sepformer_bisect_ft: all streams 44/48 = 92%; streams with SI-SNR >= 0 dB 21/21 = 100%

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
