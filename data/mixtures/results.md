# Separation results

## Metrics (mean ± std over mixtures, dB)

| method | SIR_in | n | SDR | SIR | SAR | SI-SNR |
|---|---|---|---|---|---|---|
| mixture | -5 | 12 | -4.85 ± 0.12 | -4.85 ± 0.12 | 149.07 ± 0.24 | -4.97 ± 0.10 |
| mixture | +0 | 12 | 0.08 ± 0.06 | 0.08 ± 0.06 | 149.03 ± 0.04 | 0.02 ± 0.06 |
| mixture | +5 | 12 | 5.05 ± 0.04 | 5.05 ± 0.04 | 148.99 ± 0.04 | 5.01 ± 0.03 |
| nmf_supervised | -5 | 12 | -1.94 ± 1.71 | 0.65 ± 1.90 | 4.35 ± 0.60 | -2.98 ± 1.70 |
| nmf_supervised | +0 | 12 | 2.09 ± 1.50 | 5.78 ± 1.87 | 5.63 ± 0.80 | 0.65 ± 1.48 |
| nmf_supervised | +5 | 12 | 4.81 ± 1.23 | 10.71 ± 1.83 | 6.52 ± 0.87 | 2.85 ± 1.32 |
| ceemdan_nmf | -5 | 12 | -2.01 ± 1.64 | 0.50 ± 1.80 | 4.43 ± 0.58 | -3.01 ± 1.65 |
| ceemdan_nmf | +0 | 12 | 2.03 ± 1.46 | 5.63 ± 1.81 | 5.66 ± 0.79 | 0.64 ± 1.47 |
| ceemdan_nmf | +5 | 12 | 4.79 ± 1.22 | 10.59 ± 1.79 | 6.54 ± 0.88 | 2.86 ± 1.34 |
| nmf_swap | -5 | 12 | -1.94 ± 1.71 | 0.65 ± 1.90 | 4.35 ± 0.60 | -2.98 ± 1.70 |
| nmf_swap | +0 | 12 | 2.09 ± 1.50 | 5.78 ± 1.87 | 5.63 ± 0.80 | 0.65 ± 1.48 |
| nmf_swap | +5 | 12 | 4.81 ± 1.23 | 10.71 ± 1.83 | 6.52 ± 0.87 | 2.85 ± 1.32 |
| sepid_full | -5 | 12 | -2.01 ± 1.64 | 0.50 ± 1.80 | 4.43 ± 0.58 | -3.01 ± 1.65 |
| sepid_full | +0 | 12 | 2.03 ± 1.46 | 5.63 ± 1.81 | 5.66 ± 0.79 | 0.64 ± 1.47 |
| sepid_full | +5 | 12 | 4.79 ± 1.22 | 10.59 ± 1.79 | 6.54 ± 0.88 | 2.86 ± 1.34 |
| oracle_irm | -5 | 12 | 9.16 ± 0.74 | 14.42 ± 1.15 | 10.87 ± 0.54 | 8.80 ± 0.81 |
| oracle_irm | +0 | 12 | 11.81 ± 0.66 | 16.20 ± 1.02 | 13.90 ± 0.46 | 11.54 ± 0.71 |
| oracle_irm | +5 | 12 | 14.69 ± 0.58 | 18.24 ± 0.90 | 17.30 ± 0.36 | 14.49 ± 0.62 |

## Improvement over the unprocessed mixture

| method | SIR_in | n | SDRi | SI-SNRi |
|---|---|---|---|---|
| mixture | -5 | 12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| mixture | +0 | 12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| mixture | +5 | 12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| nmf_supervised | -5 | 12 | 2.91 ± 1.73 | 1.99 ± 1.70 |
| nmf_supervised | +0 | 12 | 2.01 ± 1.51 | 0.63 ± 1.47 |
| nmf_supervised | +5 | 12 | -0.24 ± 1.23 | -2.17 ± 1.31 |
| ceemdan_nmf | -5 | 12 | 2.84 ± 1.66 | 1.96 ± 1.66 |
| ceemdan_nmf | +0 | 12 | 1.95 ± 1.47 | 0.62 ± 1.47 |
| ceemdan_nmf | +5 | 12 | -0.26 ± 1.22 | -2.15 ± 1.34 |
| nmf_swap | -5 | 12 | 2.91 ± 1.73 | 1.99 ± 1.70 |
| nmf_swap | +0 | 12 | 2.01 ± 1.51 | 0.63 ± 1.47 |
| nmf_swap | +5 | 12 | -0.24 ± 1.23 | -2.17 ± 1.31 |
| sepid_full | -5 | 12 | 2.84 ± 1.66 | 1.96 ± 1.66 |
| sepid_full | +0 | 12 | 1.95 ± 1.47 | 0.62 ± 1.47 |
| sepid_full | +5 | 12 | -0.26 ± 1.22 | -2.15 ± 1.34 |
| oracle_irm | -5 | 12 | 14.01 ± 0.78 | 13.76 ± 0.81 |
| oracle_irm | +0 | 12 | 11.73 ± 0.68 | 11.52 ± 0.71 |
| oracle_irm | +5 | 12 | 9.64 ± 0.59 | 9.48 ± 0.62 |

## Comparison vs nmf_supervised (baseline)

Mean difference per target segment with 95% bootstrap CI over segments (2000 resamples).

| method | metric | mean diff (dB) | 95% CI | segments | |
|---|---|---|---|---|---|
| ceemdan_nmf | sdr | -0.05 | [-0.11, +0.01] | 6 |  |
| ceemdan_nmf | si_snr | -0.01 | [-0.05, +0.02] | 6 |  |
| nmf_swap | sdr | +0.00 | [+0.00, +0.00] | 6 |  |
| nmf_swap | si_snr | +0.00 | [+0.00, +0.00] | 6 |  |
| sepid_full | sdr | -0.05 | [-0.11, +0.01] | 6 |  |
| sepid_full | si_snr | -0.01 | [-0.05, +0.02] | 6 |  |

## Note

- `mixture` is the lower bound (no processing). `oracle_irm` is the upper bound for ratio-mask methods only, not an absolute ceiling.
- n counts mixtures, which are not independent: each target segment appears in 6 mixtures. Comparisons above resample whole segments to account for this.
