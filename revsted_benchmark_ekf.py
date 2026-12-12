"""Reproduce the published ReV-StED u=9 bias-aware bicycle EKF baseline.

Parameters and protocol conventions follow hschaefke/sideslip_bench (MIT),
observer config ekf.json. This is a comparison baseline, not an F1 estimator.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
PARAMS = {
    "m": 900.0, "Iz": 700.0, "lf": 1.0488, "lr": 0.8242,
    "steering_ratio": 20.297, "steering_offset_rad": 0.1911,
    "dt": 0.02, "vx_min": 1.0,
    "q_vy": 0.058968470289713915, "q_r": 0.0065134088523681865,
    "q_bay": 1.0, "q_br": 1e-5, "r_ay": 10.0, "r_r": 0.016027329044122046,
    "Cf": 45630.81989173305, "Cr": 97965.79898402224,
}


def estimate(rec: pd.DataFrame) -> np.ndarray:
    """Causal beta estimate (degrees) from one contiguous 50 Hz recording."""
    p = PARAMS
    vx = rec["speedo_obd"].to_numpy(float) / 3.6
    delta = (np.deg2rad(rec["SW_pos_obd"].to_numpy(float)) - p["steering_offset_rad"]) / p["steering_ratio"]
    yaw = np.deg2rad(rec["Yawrate_obd"].to_numpy(float))
    ay = rec["LatAcc_obd"].to_numpy(float)
    n = len(vx)
    beta = np.zeros(n)
    x = np.array([0.0, yaw[0], 0.0, 0.0])
    cov = np.eye(4) * 10.0
    q = np.diag(np.square([p["q_vy"], p["q_r"], p["q_bay"], p["q_br"]]))
    r_cov = np.diag(np.square([p["r_ay"], p["r_r"]]))
    eye = np.eye(4)
    for k in range(1, n):
        v = max(abs(vx[k]), p["vx_min"])
        steer = delta[k]
        a11 = -(p["Cf"] + p["Cr"]) / (p["m"] * v)
        a12 = -v - (p["Cf"] * p["lf"] - p["Cr"] * p["lr"]) / (p["m"] * v)
        a21 = -(p["Cf"] * p["lf"] - p["Cr"] * p["lr"]) / (p["Iz"] * v)
        a22 = -(p["Cf"] * p["lf"]**2 + p["Cr"] * p["lr"]**2) / (p["Iz"] * v)
        b1, b2 = p["Cf"] / p["m"], p["Cf"] * p["lf"] / p["Iz"]
        f = np.eye(4)
        f[:2, :2] += p["dt"] * np.array([[a11, a12], [a21, a22]])
        x_pred = f @ x
        x_pred[:2] += p["dt"] * np.array([b1, b2]) * steer
        h = np.array([[a11, a12 + v, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
        z_pred = h @ x_pred + np.array([b1 * steer, 0.0])
        z = np.array([ay[k], yaw[k]])
        cov_pred = f @ cov @ f.T + q
        s = h @ cov_pred @ h.T + r_cov
        gain = np.linalg.solve(s, h @ cov_pred).T
        x = x_pred + gain @ (z - z_pred)
        # Joseph form preserves positive semidefiniteness under floating-point error.
        ikh = eye - gain @ h
        cov = ikh @ cov_pred @ ikh.T + gain @ r_cov @ gain.T
        beta[k] = np.rad2deg(np.arctan2(x[0], max(vx[k], 0.5)))
        beta[k] *= np.clip((vx[k] - 0.5) / 1.5, 0.0, 1.0)
    return beta


def main() -> None:
    OUT.mkdir(exist_ok=True)
    # Frozen public split manifest: the 70/10/20 time-continuous split puts
    # the test tail of recording 6 (146,405 rows) and all of recording 7
    # (41,261 rows) in test. Reset the causal observer at each test sequence.
    test_specs = [(RAW / "Recording_6_ReVSTED.csv", 47_394),
                  (RAW / "Recording_7_ReVSTED.csv", 0)]
    all_true, all_pred = [], []
    per_record = []
    test_rows = 0
    for path, start in test_specs:
        if not path.exists():
            raise FileNotFoundError(f"Required benchmark test recording missing: {path}")
        df = pd.read_csv(path).iloc[start:].reset_index(drop=True)
        test_rows += len(df)
        # Match the frozen test split: contiguous test segment, causal state reset.
        pred = estimate(df)
        target = df["Correvit_vehiclesideslip_angle_COG"].to_numpy(float)
        speed_kmh = df["speedo_obd"].to_numpy(float)
        use = (np.arange(len(df)) >= 20) & (speed_kmh >= 5.0)
        err = pred[use] - target[use]
        rec_metrics = {
            "recording": path.name, "samples_scored": int(use.sum()),
            "rmse_deg": float(np.sqrt(np.mean(err**2))),
            "mae_deg": float(np.mean(np.abs(err))),
            "p95_abs_error_deg": float(np.quantile(np.abs(err), .95)),
        }
        per_record.append(rec_metrics)
        all_true.append(target[use]); all_pred.append(pred[use])
        print(f"{path.name}: RMSE {rec_metrics['rmse_deg']:.3f} deg, MAE {rec_metrics['mae_deg']:.3f} deg", flush=True)
    y = np.concatenate(all_true); yhat = np.concatenate(all_pred)
    err = yhat-y
    summary = {
        "method": "Published ReV-StED u=9 bias-aware EKF baseline reproduction",
        "parameter_source": "hschaefke/sideslip_bench configs/observers/ekf.json",
        "protocol": "frozen sideslip_bench time-continuous 70/10/20 test split; recording 6 test tail (starts at row 47,394) and recording 7; causal state reset per segment; score after 20-sample warmup with speed >= 5 km/h",
        "recordings": len(per_record), "samples_scored": int(len(y)),
        "test_split_rows": test_rows,
        "expected_manifest_test_rows": 187666,
        "pooled_rmse_deg": float(np.sqrt(np.mean(err**2))),
        "pooled_mae_deg": float(np.mean(np.abs(err))),
        "pooled_p95_abs_error_deg": float(np.quantile(np.abs(err), .95)),
        "per_recording": per_record,
        "limitations": ["same research vehicle dataset used by the source benchmark; not independent vehicle validation", "published parameters are tuned for this dataset and its documented protocol", "not an F1 car model and not operational clearance"],
    }
    if summary["test_split_rows"] != summary["expected_manifest_test_rows"]:
        raise RuntimeError("Local test rows do not match the frozen benchmark split manifest")
    (OUT / "revsted_published_ekf_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k != "per_recording"}, indent=2))


if __name__ == "__main__":
    main()
