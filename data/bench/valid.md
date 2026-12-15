# Balanced IndoMix benchmark: valid

SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus 4 others. CI: bootstrap over groups of speakers. Speakers are reused across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.

| n | combo | mixtures | speakers | pretrained | ft2b_ft3 | ft2b_ft3 - pretrained (95% CI) |
|---|---|---|---|---|---|---|
| 2 | FF | 60 | 4 | 6.90 | 13.36 | +6.46 [+4.85, +7.95] |
| 2 | FM | 58 | 25 | 9.28 | 15.43 | +6.15 [+5.28, +7.00] |
| 2 | MM | 53 | 23 | 5.91 | 12.34 | +6.42 [+5.02, +7.77] |
| 3 | FFF | 50 | 4 | 8.50 | 11.46 | +2.96 [+1.95, +4.00] |
| 3 | FFM | 43 | 24 | 8.00 | 12.98 | +4.98 [+3.78, +6.12] |
| 3 | FMM | 46 | 26 | 6.00 | 12.08 | +6.08 [+5.07, +7.09] |
| 3 | MMM | 43 | 23 | 4.41 | 10.86 | +6.45 [+5.27, +7.57] |
| 4 | FFFF | 40 | 4 | 2.21 | 5.78 | +3.57 (one group, no CI) |
| 4 | FFFM | 38 | 24 | 2.93 | 5.71 | +2.79 [+1.94, +3.58] |
| 4 | FFMM | 36 | 25 | 3.12 | 5.88 | +2.76 [+1.80, +3.70] |
| 4 | FMMM | 37 | 27 | 2.82 | 5.20 | +2.39 [+1.49, +3.30] |
| 4 | MMMM | 32 | 23 | 2.28 | 4.85 | +2.57 [+1.64, +3.44] |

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
