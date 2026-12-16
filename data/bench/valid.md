# Balanced IndoMix benchmark: valid

SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus 4 others. CI: bootstrap over groups of speakers. Speakers are reused across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.

| n | combo | mixtures | speakers | pretrained | ft2b_ft3 | ft4 | ft2b_ft3 - pretrained (95% CI) | ft4 - pretrained (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 2 | FF | 60 | 4 | 6.90 | 13.36 | n/a | +6.46 [+4.85, +7.95] | n/a |
| 2 | FM | 58 | 25 | 9.28 | 15.43 | n/a | +6.15 [+5.28, +7.00] | n/a |
| 2 | MM | 53 | 23 | 5.91 | 12.34 | n/a | +6.42 [+5.02, +7.77] | n/a |
| 3 | FFF | 50 | 4 | 8.50 | 11.46 | n/a | +2.96 [+1.95, +4.00] | n/a |
| 3 | FFM | 43 | 24 | 8.00 | 12.98 | n/a | +4.98 [+3.78, +6.12] | n/a |
| 3 | FMM | 46 | 26 | 6.00 | 12.08 | n/a | +6.08 [+5.07, +7.09] | n/a |
| 3 | MMM | 43 | 23 | 4.41 | 10.86 | n/a | +6.45 [+5.27, +7.57] | n/a |
| 4 | FFFF | 40 | 4 | 2.21 | 5.78 | 7.85 | +3.57 (one group, no CI) | +5.64 (one group, no CI) |
| 4 | FFFM | 38 | 24 | 2.93 | 5.71 | 8.47 | +2.79 [+1.94, +3.58] | +5.54 [+4.71, +6.36] |
| 4 | FFMM | 36 | 25 | 3.12 | 5.88 | 9.02 | +2.76 [+1.80, +3.70] | +5.90 [+4.89, +6.77] |
| 4 | FMMM | 37 | 27 | 2.82 | 5.20 | 8.78 | +2.39 [+1.49, +3.30] | +5.97 [+5.13, +6.73] |
| 4 | MMMM | 32 | 23 | 2.28 | 4.85 | 7.40 | +2.57 [+1.64, +3.44] | +5.12 [+4.39, +5.85] |

## Label confidence: ft2b_ft3

labels: 1620, correct 81.4%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 11.4% | 37.7% | 86.9% |
| 0.05 | 28.3% | 71.9% | 92.7% |
| 0.10 | 42.5% | 89.7% | 96.7% |
| 0.15 | 57.7% | 96.0% | 98.3% |
| 0.20 | 72.8% | 98.3% | 98.9% |
| 0.25 | 84.6% | 99.7% | 99.6% |
| 0.30 | 92.6% | 99.7% | 99.2% |

## Label confidence: ft4

labels: 732, correct 72.8%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 16.0% | 34.7% | 78.9% |
| 0.05 | 39.1% | 73.9% | 88.3% |
| 0.10 | 59.4% | 91.0% | 93.9% |
| 0.15 | 75.5% | 97.5% | 97.2% |
| 0.20 | 86.2% | 100.0% | 100.0% |
| 0.25 | 93.0% | 100.0% | 100.0% |
| 0.30 | 97.4% | 100.0% | 100.0% |

## Label confidence: pretrained

labels: 1620, correct 65.6%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 22.1% | 45.6% | 76.0% |
| 0.05 | 42.8% | 76.5% | 85.9% |
| 0.10 | 58.0% | 89.0% | 91.0% |
| 0.15 | 71.0% | 95.5% | 94.7% |
| 0.20 | 81.6% | 98.6% | 97.3% |
| 0.25 | 90.5% | 99.5% | 98.1% |
| 0.30 | 94.9% | 100.0% | 100.0% |
