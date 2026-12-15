# 2-speaker separation on the party recordings

72 pairs (12 mixtures x 6 speaker pairs, 0 dB). Mean ± std over speaker-pair rows. Selection: ECAPA label vs true owner (one-to-one SI-SNR), chance = 50%.

| method | SI-SNRi | SDRi | selection |
|---|---|---|---|
| sepformer2 |  12.62 ± 4.70 |  13.33 ± 4.77 | 144/144 = 100% |
| sepformer2_ft |  12.54 ± 4.91 |  13.26 ± 5.09 | 142/144 = 99% |

- fine-tuned minus pretrained, si_snr: -0.08 dB [-0.87, +0.70] (95% bootstrap CI over pairs)
- fine-tuned minus pretrained, sdr: -0.07 dB [-0.88, +0.72] (95% bootstrap CI over pairs)

Notes:
- Pairs reuse the same short recordings across mixtures and pairs: rows are correlated, so the CI is optimistic.
- 8 kHz models: content above 4 kHz counts as error against the 16 kHz references.
