"""Evaluate the existing bicycle-model EKF on public ReV-StED measurements.

The final 40% of Recording 7 is held out chronologically. Steering ratio is
selected on the first 60% only; ground truth is never fed to the filter.
"""
from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ekf_vehicle_state import run_filter  # noqa: E402

DATA = ROOT / "data" / "raw" / "Recording_7_ReVSTED.csv"
OUT = ROOT / "outputs"


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, default=DATA,
                        help="Path to a ReV-StED Recording_N_ReVSTED.csv")
    parser.add_argument("--steering-ratio", type=float, default=None,
                        help="Use a fixed steering-wheel ratio calibrated elsewhere")
    parser.add_argument("--steering-sign", type=float, choices=(-1.0, 1.0), default=None,
                        help="Use a fixed steering sign calibrated elsewhere")
    parser.add_argument("--calibration-source", default=None,
                        help="Label the recording/source used for a fixed steering ratio")
    args = parser.parse_args()
    data_path = args.recording
    if not data_path.exists():
        raise FileNotFoundError(f"Download a CC BY 4.0 ReV-StED recording to {data_path}")
    df = pd.read_csv(data_path)
    # Documented channels: speed km/h, steering-wheel position degrees,
    # yaw rate degrees/s, lateral acceleration m/s^2, time seconds.
    frame = pd.DataFrame({
        "time": df["INS_time_sec"], "speed": df["speedo_obd"] / 3.6,
        "sw": df["SW_pos_obd"], "yaw": np.deg2rad(df["Yawrate_obd"]),
        "ay": df["LatAcc_obd"], "gt": df["Correvit_vehiclesideslip_angle_COG"],
        "adma": df["side_slip_angle_adma_poi"],
    }).replace([np.inf, -np.inf], np.nan).dropna()
    # Stationary samples and implausible intervals are not informative for beta.
    usable = (frame.speed > 3.0) & frame.time.diff().fillna(.02).between(.015, .03)
    positions = np.flatnonzero(usable.to_numpy())
    if not len(positions):
        raise ValueError("No moving, regularly sampled segment found")
    groups = np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)
    frame = frame.iloc[max(groups, key=len)].reset_index(drop=True)
    # Keep only the longest contiguous moving run so integration never crosses gaps.
    dt = float(frame.time.diff().median())
    cut = int(len(frame) * .60)
    train, test = frame.iloc[:cut], frame.iloc[cut:]

    # A representative passenger-car prior. This is intentionally not fitted
    # to the held-out reference; steering-wheel ratio alone is calibrated.
    params = {"mass": 1500.0, "yaw_inertia": 2500.0, "front_axle": 1.15,
              "rear_axle": 1.55, "cornering_front": 80000.0,
              "cornering_rear": 85000.0, "mu": 0.9}
    # Choose steering direction and ratio solely on the training segment.
    meta = {"sensor_noise_sd": {"yaw_rate_rad_s": np.deg2rad(0.25),
                                "lateral_accel_mps2": 0.20},
            "nis_gate_threshold": 13.82}
    if args.steering_ratio is not None:
        steer_ratio = args.steering_ratio
        steer_sign = args.steering_sign if args.steering_sign is not None else 1.0
        train_rmse = None
        calibration_stride = None
    else:
        ratios = np.arange(8.0, 25.1, 2.0)
        calibration_stride = 5
        calibration = train.iloc[::calibration_stride]
        candidates = []
        for sign in (-1.0, 1.0):
            for ratio in ratios:
                steer = np.deg2rad(calibration.sw.to_numpy() * sign / ratio)
                vx = calibration.speed.to_numpy()
                z = np.column_stack([calibration.yaw, calibration.ay])
                estimates, *_ = run_filter(steer, vx, z, dt * calibration_stride, params, meta)
                beta = np.rad2deg(np.arctan2(estimates[:, 0], vx))
                # Avoid filter initialization transient when calibrating.
                score = rmse(beta[20:], calibration["gt"].to_numpy()[20:])
                candidates.append((score, sign, float(ratio)))
        train_rmse, steer_sign, steer_ratio = min(candidates)

    def apply(part):
        vx = part.speed.to_numpy()
        steer = np.deg2rad(part.sw.to_numpy() * steer_sign / steer_ratio)
        z = np.column_stack([part.yaw, part.ay])
        est, _, _, _, nis, accepted = run_filter(steer, vx, z, dt, params, meta,
                                                   return_diagnostics=True)
        return np.rad2deg(np.arctan2(est[:, 0], vx)), nis, accepted

    beta_all, nis_all, accepted_all = apply(frame)
    beta_pred = beta_all[cut:]
    rejected = ~accepted_all
    rejected_fraction = float(np.mean(rejected))
    longest_reject_run = max((len(chunk) for chunk in np.split(np.flatnonzero(rejected),
                               np.flatnonzero(np.diff(np.flatnonzero(rejected)) > 1) + 1)
                               if len(chunk)), default=0)
    # Sensor/direct-estimate baselines; Correvit is scoring reference, ADMA
    # side-slip-at-POI is a second independent reference channel.
    gt = test["gt"].to_numpy()
    adma = test.adma.to_numpy()
    zero = np.zeros_like(gt)
    metrics = {
        "dataset": f"ReV-StED {data_path.name} (Zenodo record 15270060, CC BY 4.0)",
        "samples_after_speed_and_time_filter": int(len(frame)),
        "train_samples": int(len(train)), "test_samples": int(len(test)),
        "time_split_fraction": 0.60, "sample_interval_s": dt,
        "steering_ratio_calibration_stride": calibration_stride,
        "input_units": {"speed": "m/s converted from km/h", "steering": "degrees converted to road-wheel radians using calibrated ratio", "yaw_rate": "rad/s converted from deg/s", "lateral_acceleration": "m/s^2"},
        "steering_sign": steer_sign, "steering_ratio": steer_ratio,
        "steering_ratio_source": (args.calibration_source or "fixed externally supplied value") if args.steering_ratio is not None else "calibrated on this recording's first 60%",
        "train_rmse_vs_correvit_deg": train_rmse,
        "test_correvit_sideslip_rmse_deg": rmse(beta_pred, gt),
        "test_correvit_sideslip_mae_deg": float(np.mean(np.abs(beta_pred - gt))),
        "test_zero_sideslip_rmse_deg": rmse(zero, gt),
        "test_adma_vs_correvit_rmse_deg": rmse(adma, gt),
        "test_filter_vs_adma_rmse_deg": rmse(beta_pred, adma),
        "test_correvit_reference_std_deg": float(np.std(gt)),
        "nis_gate_threshold_99_9pct_chi2_df2": meta["nis_gate_threshold"],
        "sensor_updates_rejected_fraction": rejected_fraction,
        "longest_consecutive_rejected_updates": int(longest_reject_run),
        "operational_monitor_status": "DEGRADED" if rejected_fraction > .01 or longest_reject_run > 5 else "RESEARCH_ONLY",
        "operational_gate": {"status": "NO_GO",
                             "reasons": [
                                 f"NIS monitor rejected {rejected_fraction:.1%} of updates and had a {longest_reject_run}-sample consecutive rejection run.",
                                 "Validation is limited to road-car recordings with generic vehicle parameters.",
                                 "No independent F1 vehicle or hardware-in-the-loop validation is available.",
                             ]},
        "limitations": ["one chronological held-out segment from one recording", "unless externally fixed, steering ratio is calibrated on that recording's earlier segment", "generic passenger-car model parameters, not vehicle identification", "the reference vehicle and manoeuvres do not represent an F1 car", "no claim of deployment or safety suitability"],
    }
    OUT.mkdir(exist_ok=True)
    suffix = data_path.stem.lower()
    (OUT / f"{suffix}_real_data_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows = pd.DataFrame({"time_s": test.time.to_numpy(), "sideslip_correvit_deg": gt,
                         "sideslip_adma_poi_deg": adma, "sideslip_ekf_deg": beta_pred,
                         "normalized_innovation_squared": nis_all[cut:],
                         "measurement_update_accepted": accepted_all[cut:]})
    rows.to_csv(OUT / f"{suffix}_real_data_test_predictions.csv", index=False)
    report = f"""# Real-data EKF validation: {data_path.name}

## Result

This is a check against recorded vehicle measurements. On the chronological held-out 40% segment of **{data_path.name}** ({len(test):,} samples), sideslip RMSE against the Correvit COG reference is **{metrics['test_correvit_sideslip_rmse_deg']:.3f}°** and MAE is **{metrics['test_correvit_sideslip_mae_deg']:.3f}°**. The zero-sideslip baseline RMSE is {metrics['test_zero_sideslip_rmse_deg']:.3f}°. The ADMA POI reference differs from Correvit COG by {metrics['test_adma_vs_correvit_rmse_deg']:.3f}° RMSE, illustrating reference-location/sensor disagreement.

## Protocol

The dataset dictionary documents speed in km/h, steering-wheel position in degrees, yaw rate in degrees/s, and lateral acceleration in m/s². Inputs were converted to SI. We removed samples below 3 m/s and irregular time steps, then split the ordered recording 60/40. The bicycle-model EKF sees steering, speed, yaw rate, and lateral acceleration only. {('Steering ratio/sign were fixed from ' + (args.calibration_source or 'an external calibration') + ' and were not tuned on this recording. ' if args.steering_ratio is not None else 'Steering direction and ratio were calibrated on the first 60%; the held-out reference was used only for final scoring. ')}A 99.9% chi-square NIS gate rejects inconsistent measurement updates. Here it rejected {rejected_fraction:.1%} of updates, with a longest rejection run of {longest_reject_run} samples; monitor status is **{metrics['operational_monitor_status']}**. This flags strong model/noise mismatch and prevents treating the output as a trusted live estimate. The remaining vehicle parameters are generic passenger-car priors.

## Limits

This is one held-out time segment of one road-vehicle recording, not an independent vehicle or track. Consecutive samples are correlated, and model parameters are not identified for this vehicle. It is a real-data benchmark result, not evidence of F1 accuracy or safety. The underlying project model still needs cross-recording evaluation and vehicle parameter identification before stronger claims.

Source: [official ReV-StED repository and data dictionary](https://github.com/MB-Team-THI/UAHL-RevStED); [Zenodo dataset record](https://doi.org/10.5281/zenodo.15270060).
"""
    (OUT / f"{suffix}_real_data_validation.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
