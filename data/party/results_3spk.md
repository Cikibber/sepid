# 3-speaker separation on the party recordings

48 subsets (12 mixtures x 4 speaker subsets, equal loudness). Mean ± std over speaker-subset rows. Selection: ECAPA label vs true owner (one-to-one SI-SNR), chance = 33%.

| method | SI-SNRi | SDRi | selection |
|---|---|---|---|
| sepformer3 |   9.98 ± 3.15 |  10.45 ± 3.13 | 144/144 = 100% |
| sepformer3_ft |  10.88 ± 4.18 |  11.41 ± 4.11 | 144/144 = 100% |

- fine-tuned minus pretrained, si_snr: +0.90 dB [+0.19, +1.60] (95% bootstrap CI over subsets)
- fine-tuned minus pretrained, sdr: +0.96 dB [+0.26, +1.65] (95% bootstrap CI over subsets)

Notes:
- Subsets reuse the same short recordings across mixtures: rows are correlated, so the CI is optimistic.
- 8 kHz models: content above 4 kHz counts as error against the 16 kHz references.
