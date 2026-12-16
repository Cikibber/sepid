# Balanced team recordings benchmark: team

SI-SNRi in dB at 8 kHz, best stream order. Labels: ECAPA against the people in the mixture plus 4 others. CI: bootstrap over groups of speakers. Speakers are reused across groups, so the CI is too narrow: read it as indicative. F/M: gender label, or pitch when the speaker has none.

| n | combo | mixtures | speakers | pretrained | ft2b_ft3 | ft4 | ft2b_ft3 - pretrained (95% CI) | ft4 - pretrained (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 2 | FF | 60 | 4 | 7.50 | 9.43 | n/a | +1.94 [+0.29, +3.53] | n/a |
| 2 | FM | 60 | 8 | 14.67 | 17.31 | n/a | +2.64 [+1.84, +3.55] | n/a |
| 2 | MM | 60 | 4 | 12.51 | 14.79 | n/a | +2.28 [+0.96, +3.62] | n/a |
| 3 | FFF | 50 | 4 | 4.07 | 5.86 | n/a | +1.79 [+1.55, +2.11] | n/a |
| 3 | FFM | 50 | 8 | 9.68 | 12.16 | n/a | +2.49 [+1.81, +3.16] | n/a |
| 3 | FMM | 50 | 8 | 12.72 | 15.10 | n/a | +2.38 [+1.72, +3.10] | n/a |
| 3 | MMM | 50 | 4 | 9.40 | 11.55 | n/a | +2.14 [+1.08, +3.40] | n/a |
| 4 | FFFF | 40 | 4 | 1.44 | 1.74 | 2.55 | +0.29 (one group, no CI) | +1.11 (one group, no CI) |
| 4 | FFFM | 40 | 8 | 3.25 | 4.44 | 6.29 | +1.19 [+0.85, +1.58] | +3.04 [+2.63, +3.43] |
| 4 | FFMM | 40 | 8 | 3.70 | 5.32 | 7.51 | +1.62 [+1.21, +2.06] | +3.81 [+3.14, +4.49] |
| 4 | FMMM | 40 | 8 | 3.92 | 5.03 | 8.45 | +1.11 [+0.82, +1.55] | +4.53 [+3.72, +5.32] |
| 4 | MMMM | 40 | 4 | 3.39 | 4.37 | 7.19 | +0.98 (one group, no CI) | +3.79 (one group, no CI) |

## Label confidence: ft2b_ft3

labels: 1760, correct 79.9%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 17.8% | 44.4% | 86.4% |
| 0.05 | 34.4% | 73.2% | 91.8% |
| 0.10 | 49.5% | 88.4% | 95.4% |
| 0.15 | 64.3% | 94.9% | 97.1% |
| 0.20 | 78.3% | 99.2% | 99.2% |
| 0.25 | 89.8% | 100.0% | 100.0% |
| 0.30 | 96.3% | 100.0% | 100.0% |

## Label confidence: ft4

labels: 800, correct 68.9%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 30.6% | 43.4% | 74.6% |
| 0.05 | 51.4% | 70.3% | 81.0% |
| 0.10 | 66.6% | 83.1% | 84.3% |
| 0.15 | 78.0% | 92.8% | 89.8% |
| 0.20 | 88.2% | 98.0% | 94.7% |
| 0.25 | 95.5% | 100.0% | 100.0% |
| 0.30 | 99.8% | 100.0% | 100.0% |

## Label confidence: pretrained

labels: 1760, correct 73.8%

| margin cut-off | flagged | wrong labels caught | correct when not flagged |
|---|---|---|---|
| 0.00 | 21.5% | 47.6% | 82.5% |
| 0.05 | 39.1% | 72.7% | 88.2% |
| 0.10 | 54.3% | 87.9% | 93.0% |
| 0.15 | 68.8% | 96.8% | 97.3% |
| 0.20 | 82.0% | 98.7% | 98.1% |
| 0.25 | 91.4% | 100.0% | 100.0% |
| 0.30 | 96.4% | 100.0% | 100.0% |
