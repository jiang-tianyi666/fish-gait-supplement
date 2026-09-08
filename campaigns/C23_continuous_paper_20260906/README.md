# C23 continuous-control data archive

This archive contains the five C23 continuous-control trials.

## Formal N=5 summary

- Target speed: 0.24530 m/s
- Continuous frequency: 0.980 Hz
- Startup frequency/amplitude: 2.3 Hz / 0.46
- Continuous-entry threshold: 0.190 m/s
- Mean speed: 0.23944 ± 0.00433 m/s (sample SD, CV 1.81%)
- Difference from target: -2.39%
- Mean CoT: 7.831 ± 0.142 (sample SD, CV 1.81%)
- Tracking and UDP coverage: 100% for all selected measurement windows

| Repeat | Trial | Speed (m/s) | Target difference | CoT | Period-mean CV | Relative slope |
|---:|---|---:|---:|---:|---:|---:|
| 1 | C23_continuous_r01_a01_053455_207964 | 0.24641 | +0.45% | 7.765 | 1.39% | 1.93%/s |
| 2 | C23_continuous_r02_a01_053533_107824 | 0.23525 | -4.10% | 8.034 | 1.44% | 2.00%/s |
| 3 | C23_continuous_r03_a01_053611_322584 | 0.23796 | -2.99% | 7.844 | 1.43% | 1.98%/s |
| 4 | C23_continuous_r04_a01_053649_864602 | 0.23710 | -3.34% | 7.866 | 0.71% | 0.98%/s |
| 5 | C23_continuous_r05_a01_053727_063017 | 0.24045 | -1.98% | 7.649 | 1.03% | 1.43%/s |

## Window-selection rule

The fish traversed the full safe pool length under continuous swimming. Post-processing selected the earliest complete post-settle window satisfying the frozen criteria: speed within ±5% of 0.24530 m/s, period-mean CV no greater than 5%, and absolute relative speed slope no greater than 2%/s. Speed was computed from two-dimensional path length divided by window duration; CoT was energy divided by mass and path length.

## Contents

- `formal_N5/raw_data/`: five formal raw trials; each contains `samples.jsonl`, `samples.npz`, firmware status, host events, and metadata.
- `formal_N5/processed/`: per-trial metrics and `summary.csv`.
- `formal_N5/plan_snapshot.json`: exact formal-run plan and hardware configuration snapshot.
- `protocol/`: frozen plan plus acquisition and analysis scripts used for this archive.

## Source runs

- Formal N=5: `multicycle_replay_20260906_053433_930871`

