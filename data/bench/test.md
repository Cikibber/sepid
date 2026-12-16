# Balanced IndoMix benchmark: test

SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus 4 others. CI: bootstrap over groups of speakers. Speakers are reused across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.

| n | combo | mixtures | speakers | pretrained | ft2b_ft3 | ft4 | ft2b_ft3 - pretrained (95% CI) | ft4 - pretrained (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 2 | FF | 55 | 8 | 9.82 | 14.79 | n/a | +4.96 [+3.74, +6.36] | n/a |
| 2 | FM | 54 | 32 | 11.72 | 17.52 | n/a | +5.80 [+4.69, +7.11] | n/a |
| 2 | MM | 56 | 28 | 6.58 | 14.42 | n/a | +7.84 [+6.63, +8.99] | n/a |
| 3 | FFF | 41 | 8 | 4.90 | 10.22 | n/a | +5.32 [+4.46, +6.16] | n/a |
| 3 | FFM | 42 | 28 | 7.87 | 13.08 | n/a | +5.21 [+4.36, +6.04] | n/a |
| 3 | FMM | 46 | 35 | 7.88 | 14.05 | n/a | +6.17 [+5.29, +7.04] | n/a |
| 3 | MMM | 40 | 28 | 5.50 | 12.88 | n/a | +7.37 [+6.09, +8.73] | n/a |
| 4 | FFFF | 34 | 8 | 2.78 | 3.88 | 6.26 | +1.09 [+0.52, +1.72] | +3.48 [+2.79, +4.19] |
| 4 | FFFM | 28 | 25 | 2.83 | 5.28 | 9.79 | +2.45 [+1.58, +3.30] | +6.96 [+6.29, +7.58] |
| 4 | FFMM | 32 | 33 | 3.45 | 6.51 | 10.03 | +3.07 [+2.19, +3.96] | +6.59 [+5.65, +7.42] |
| 4 | FMMM | 29 | 35 | 3.09 | 5.82 | 9.95 | +2.72 [+1.56, +3.91] | +6.85 [+5.75, +7.96] |
| 4 | MMMM | 31 | 28 | 2.96 | 5.01 | 8.55 | +2.04 [+1.32, +2.81] | +5.59 [+4.65, +6.55] |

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

## Label confidence: ft4

labels: 616, correct 72.9%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 16.6% | 32.9% | 78.2% |
| 0.05 | 39.6% | 76.6% | 89.5% |
| 0.10 | 58.1% | 93.4% | 95.7% |
| 0.15 | 74.0% | 98.8% | 98.8% |
| 0.20 | 86.0% | 100.0% | 100.0% |
| 0.25 | 94.2% | 100.0% | 100.0% |
| 0.30 | 97.6% | 100.0% | 100.0% |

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
