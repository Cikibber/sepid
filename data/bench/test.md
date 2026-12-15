# Balanced IndoMix benchmark: test

SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus 4 others. CI: bootstrap over groups of speakers. Speakers are reused across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.

| n | combo | mixtures | speakers | pretrained | ft2b_ft3 | ft2b_ft3 - pretrained (95% CI) |
|---|---|---|---|---|---|---|
| 2 | FF | 55 | 8 | 9.82 | 14.79 | +4.96 [+3.74, +6.36] |
| 2 | FM | 54 | 32 | 11.72 | 17.52 | +5.80 [+4.69, +7.11] |
| 2 | MM | 56 | 28 | 6.58 | 14.42 | +7.84 [+6.63, +8.99] |
| 3 | FFF | 41 | 8 | 4.90 | 10.22 | +5.32 [+4.46, +6.16] |
| 3 | FFM | 42 | 28 | 7.87 | 13.08 | +5.21 [+4.36, +6.04] |
| 3 | FMM | 46 | 35 | 7.88 | 14.05 | +6.17 [+5.29, +7.04] |
| 3 | MMM | 40 | 28 | 5.50 | 12.88 | +7.37 [+6.09, +8.73] |
| 4 | FFFF | 34 | 8 | 2.78 | 3.88 | +1.09 [+0.52, +1.72] |
| 4 | FFFM | 28 | 25 | 2.83 | 5.28 | +2.45 [+1.58, +3.30] |
| 4 | FFMM | 32 | 33 | 3.45 | 6.51 | +3.07 [+2.19, +3.96] |
| 4 | FMMM | 29 | 35 | 3.09 | 5.82 | +2.72 [+1.56, +3.91] |
| 4 | MMMM | 31 | 28 | 2.96 | 5.01 | +2.04 [+1.32, +2.81] |

## Label confidence: ft2b_ft3

labels: 1453, correct 80.2%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 10.0% | 33.7% | 85.4% |
| 0.05 | 26.5% | 69.8% | 91.9% |
| 0.10 | 42.5% | 87.2% | 95.6% |
| 0.15 | 57.5% | 94.4% | 97.4% |
| 0.20 | 71.3% | 97.6% | 98.3% |
| 0.25 | 82.8% | 99.0% | 98.8% |
| 0.30 | 90.2% | 99.7% | 99.3% |

## Label confidence: pretrained

labels: 1453, correct 68.1%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 22.1% | 44.5% | 77.3% |
| 0.05 | 40.7% | 73.9% | 85.9% |
| 0.10 | 55.6% | 86.8% | 90.5% |
| 0.15 | 68.3% | 94.6% | 94.6% |
| 0.20 | 78.7% | 98.3% | 97.4% |
| 0.25 | 87.7% | 99.1% | 97.8% |
| 0.30 | 93.5% | 99.8% | 98.9% |
