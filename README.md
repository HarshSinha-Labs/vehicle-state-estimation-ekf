# Vehicle state estimation: nonlinear EKF

[Open the interactive dashboard](https://harshsinha-labs.github.io/vehicle-state-estimation-ekf/dashboard/) · [View operational readiness](OPERATIONAL_READINESS.md)

**Portfolio scope:** This is a reproducible offline research/demo project. Its operational deployment gate remains **NO-GO**; the project-specific reasons and evidence limits are documented below and in `OPERATIONAL_READINESS.md`.

This project estimates unmeasured lateral velocity and sideslip from steering, yaw-rate, and lateral-acceleration signals using a nonlinear single-track vehicle model.

## Run

From this folder, install dependencies with `python -m pip install -r requirements.txt`, then run `python ekf_vehicle_state.py`. Python 3.10+ is recommended.

## Model and sensors

The two-state vector is `[v_y, r]`: lateral velocity and yaw rate. Longitudinal speed and steering are treated as measured inputs. Front and rear tire slip angles feed a saturating lateral-force model; the state model includes lateral-force balance and yaw moment. The EKF uses noisy yaw rate and lateral acceleration as measurements. It computes transition and measurement Jacobians by central finite differences and uses a Joseph covariance update.

The reference is a reproducible 40-second simulation. It includes varying speed, left/right steering transients, sensor noise, small unmodeled disturbances, and modest parameter mismatch between the plant and filter. The simulation exposes reference states for validation; it does not establish real-car accuracy.

## Default run result

With the included seed and parameter settings, sideslip RMSE is 0.162°; prediction-only model RMSE is 0.178°. Yaw-rate RMSE is 0.0028 rad/s versus 0.0102 rad/s for the raw gyro. These numbers measure performance only on the simulated reference.

The report also runs four-seed sensitivity cases. Doubling model-parameter mismatch raises median sideslip RMSE to about 0.321°; doubling sensor noise and mismatch gives about 0.299° sideslip RMSE and 0.0050 rad/s yaw-rate RMSE. These are still simulation-only stress checks.

## Outputs

- `outputs/metrics.json` — RMSE/MAE and sensor/model assumptions
- `outputs/state_estimates.csv` — reference, measurements, EKF and open-loop estimates
- `outputs/ekf_estimates.png` — lateral velocity, yaw rate, and sideslip estimates
- `outputs/ekf_innovations.png` — measurement residual traces
- `outputs/analysis_report.md` — method, results, and limitations

## Real-data validation

The project also includes validation on all seven public ReV-StED synchronized road-vehicle recordings, with onboard sensors and Correvit/ADMA sideslip references. The [Zenodo record](https://doi.org/10.5281/zenodo.15270060) provides the CSV recordings and a data dictionary (CC BY 4.0). Download and checksum the archive with:

```powershell
python download_revsted.py
```

The seven CSV files total about 530 MB; raw files are excluded from version control.

```powershell
python real_data_validation.py
python real_data_validation.py --recording data/raw/Recording_1_ReVSTED.csv
```

For each recording, the script selects the longest contiguous moving segment, uses an ordered 60/40 split, calibrates steering direction/ratio on the first portion, and reports the held-out Correvit comparison as `outputs/recording_N_revsted_real_data_validation.md` and `.json`. These are road-car checks with generic model parameters; they do not establish F1 performance. The downloaded data are excluded from version control.

Run the complete calibration-transfer suite with:

```powershell
python run_revsted_suite.py --steering-ratio 22
```

Recording 1's initial 60% is used to calibrate steering ratio; the ratio is fixed at 22 for recordings 2–7. Each run's final chronological 40% is scored. Across recordings 2–7 (40,731 test samples), sideslip RMSE is 1.203° versus 2.464° for the zero-sideslip baseline. However, the monitor rejects 79.2% of measurement updates, with a maximum run of 2,208 rejected samples. The filter is **DEGRADED / NO-GO** despite beating the zero baseline. The tracked [cross-record report](reports/state_estimation_cross_record.md) is included in the repository; reruns also write local detail under `outputs/`. All seven recordings share one research-vehicle context, so this does not measure independent-vehicle or F1 generalization.

The suite summary keeps the calibration run separate from the cross-record aggregate. This is repeated-run evidence from one research-vehicle context, not proof for an F1 car or other vehicle.

## Published benchmark reproduction

`revsted_benchmark_ekf.py` independently reproduces the published `sideslip_bench` u=9, four-state EKF baseline, including its documented sensor offset, model parameters, and scoring convention. Install this project's requirements first, then run:

```powershell
python revsted_benchmark_ekf.py
```

The script follows the benchmark's frozen time-continuous 70/10/20 split: the held-out test is the final 146,405 rows of Recording 6 and all 41,261 rows of Recording 7. After the 20-sample warmup and speed ≥5 km/h gate, **167,234 samples** are scored. The reproduced pooled RMSE is **0.356°**, MAE **0.259°**, and P95 absolute error **0.663°**, close to the source benchmark's reported 0.355° RMSE. The tracked [comparison metrics](reports/state_estimation_published_ekf.json) are included in this repository. This is a reproduction check against a benchmark tuned on the same dataset, not independent vehicle validation. The code and parameters are credited to [hschaefke/sideslip_bench](https://github.com/hschaefke/sideslip_bench) (MIT); the fixed split counts are recorded in its [split manifest](https://github.com/hschaefke/sideslip_bench/blob/main/results/split_manifest.json).

This published baseline is deliberately kept separate from the project's generic-parameter EKF above. The latter still has a high innovation-rejection rate and remains **DEGRADED / NO-GO**. Neither score supports F1 or safety use.

The EKF rejects sensor updates when their normalized innovation squared exceeds 13.82, a conservative two-channel chi-square gate. On the synthetic reference, the rejection rate is 0.075%; the same gate reveals a severe mismatch on ReV-StED. This monitor is a safeguard, not a fix for incorrect vehicle or sensor parameters.

## Limitations

The model assumes a flat road, known longitudinal speed, constant axle loads, and a single-track bicycle model. It omits roll/pitch, suspension, combined tire slip, tire temperature, road bank, aerodynamic effects, and many real sensor errors. A real deployment requires calibrated sensors, vehicle-specific tire parameters, and validation against independent ground truth. Do not use this prototype for vehicle control or safety decisions.
