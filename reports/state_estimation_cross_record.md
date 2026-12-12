# ReV-StED ordered cross-record validation

The suite evaluated 7 recordings. Recording 1's first 60% supplied the steering-ratio calibration; the ratio was then fixed at 22 for other recordings. Each score uses the final chronological 40% of that run.

| Recording | Test samples | Sideslip RMSE (deg) | Zero baseline RMSE (deg) | NIS updates rejected | Longest rejection run |
|---|---:|---:|---:|---:|---:|
| Recording_1_ReVSTED.csv | 5856 | 0.546 | 1.994 | 57.7% | 1083 |
| Recording_2_ReVSTED.csv | 6155 | 0.755 | 1.831 | 86.4% | 1564 |
| Recording_3_ReVSTED.csv | 5645 | 0.770 | 2.015 | 80.3% | 760 |
| Recording_4_ReVSTED.csv | 5043 | 0.868 | 2.612 | 81.9% | 1749 |
| Recording_5_ReVSTED.csv | 11408 | 1.462 | 2.829 | 86.6% | 2208 |
| Recording_6_ReVSTED.csv | 6533 | 0.604 | 1.864 | 43.9% | 1106 |
| Recording_7_ReVSTED.csv | 5947 | 1.904 | 3.050 | 93.2% | 1944 |

Across recordings 2 onward, weighted sideslip RMSE is **1.203°** versus **2.464°** for the zero-sideslip baseline. Weighted NIS rejection is **79.2%**.

## Interpretation

This is held-out repeated-run validation after transferring a calibration from Recording 1. The public recordings share one research-vehicle context, so the result does not measure generalization across vehicles. A lower sideslip RMSE than the zero baseline is not sufficient for use when the innovation monitor rejects many sensor updates. The result remains **NO-GO** for an operational estimator.

The metrics and complete per-record results are in `revsted_cross_record_summary.json` and each `recording_N_revsted_real_data_metrics.json` file.
