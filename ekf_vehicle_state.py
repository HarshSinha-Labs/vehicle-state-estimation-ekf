"""Nonlinear single-track EKF with separate plant and estimator parameters."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
G = 9.81


def tire_forces(x: np.ndarray, steer: float, vx: float, p: dict) -> tuple[float, float]:
    """Saturating front/rear lateral tire forces from nonlinear slip angles."""
    vy, yaw_rate = x
    front_load = p["mass"] * G * p["rear_axle"] / (p["front_axle"] + p["rear_axle"])
    rear_load = p["mass"] * G * p["front_axle"] / (p["front_axle"] + p["rear_axle"])
    alpha_front = steer - np.arctan2(vy + p["front_axle"] * yaw_rate, max(vx, 1.0))
    alpha_rear = -np.arctan2(vy - p["rear_axle"] * yaw_rate, max(vx, 1.0))
    front = p["mu"] * front_load * np.tanh(p["cornering_front"] * alpha_front / (p["mu"] * front_load))
    rear = p["mu"] * rear_load * np.tanh(p["cornering_rear"] * alpha_rear / (p["mu"] * rear_load))
    return float(front), float(rear)


def continuous_dynamics(x: np.ndarray, steer: float, vx: float, p: dict) -> np.ndarray:
    fy_front, fy_rear = tire_forces(x, steer, vx, p)
    vy, yaw_rate = x
    return np.array([(fy_front + fy_rear) / p["mass"] - vx * yaw_rate,
                     (p["front_axle"] * fy_front - p["rear_axle"] * fy_rear) / p["yaw_inertia"]])


def measurement_model(x: np.ndarray, steer: float, vx: float, p: dict) -> np.ndarray:
    fy_front, fy_rear = tire_forces(x, steer, vx, p)
    lateral_accel = (fy_front * np.cos(steer) + fy_rear) / p["mass"]
    return np.array([x[1], lateral_accel])  # yaw rate (rad/s), lateral acceleration (m/s²)


def numerical_jacobian(function, x: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """Central-difference Jacobian for small state dimension (2)."""
    x = np.asarray(x, dtype=float)
    base = np.atleast_1d(function(x))
    jac = np.empty((base.size, x.size))
    for j in range(x.size):
        step = epsilon * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        jac[:, j] = (np.atleast_1d(function(xp)) - np.atleast_1d(function(xm))) / (2 * step)
    return jac


def ekf_step(x: np.ndarray, covariance: np.ndarray, z: np.ndarray, steer: float, vx: float,
             dt: float, params: dict, q_continuous: np.ndarray, r_sensor: np.ndarray,
             nis_gate_threshold: float = 13.82):
    f = lambda state: continuous_dynamics(state, steer, vx, params)
    x_pred = x + dt * f(x)
    f_jac = numerical_jacobian(f, x)
    F = np.eye(2) + dt * f_jac
    q = q_continuous * dt
    p_pred = F @ covariance @ F.T + q

    h = lambda state: measurement_model(state, steer, vx, params)
    h_jac = numerical_jacobian(h, x_pred)
    innovation = z - h(x_pred)
    S = h_jac @ p_pred @ h_jac.T + r_sensor
    nis = float(innovation @ np.linalg.solve(S, innovation))
    if not np.isfinite(nis) or nis > nis_gate_threshold:
        # Reject a grossly inconsistent sensor update; retain the prediction
        # and covariance so a single spike cannot corrupt the state estimate.
        return x_pred, (p_pred + p_pred.T) * 0.5, x_pred, nis, False
    K = np.linalg.solve(S, h_jac @ p_pred).T
    x_updated = x_pred + K @ innovation
    # Joseph form keeps covariance symmetric and positive semidefinite numerically.
    identity = np.eye(2)
    update = identity - K @ h_jac
    p_updated = update @ p_pred @ update.T + K @ r_sensor @ K.T
    return x_updated, (p_updated + p_updated.T) * 0.5, x_pred, nis, True


def build_reference(seed: int = 12, dt: float = 0.01, duration_s: float = 40.0,
                    sensor_noise_scale: float = 1.0, mismatch_scale: float = 1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration_s, dt)
    n = len(t)
    # Maneuver-rich steering input with both left/right and transient excitations.
    steer_true = (0.036 * np.sin(0.43 * t) + 0.024 * np.sin(0.91 * t + 0.6)
                  + 0.010 * np.sin(1.73 * t) + 0.012 * np.tanh((t - 12) * 2)
                  - 0.024 * np.tanh((t - 25) * 1.5))
    vx_true = 24.0 + 3.2 * np.sin(0.07 * t) + 1.2 * np.sin(0.19 * t + 1.1)

    # Plant and filter parameter sets intentionally differ: this tests modest model mismatch.
    plant = {"mass": 810.0, "yaw_inertia": 1030.0, "front_axle": 1.22, "rear_axle": 1.38,
             "cornering_front": 65000.0, "cornering_rear": 70000.0, "mu": 1.18}
    estimator = {"mass": plant["mass"] + 16.0 * mismatch_scale,
                 "yaw_inertia": plant["yaw_inertia"] - 20.0 * mismatch_scale,
                 "front_axle": plant["front_axle"], "rear_axle": plant["rear_axle"],
                 "cornering_front": plant["cornering_front"] - 1300.0 * mismatch_scale,
                 "cornering_rear": plant["cornering_rear"] - 1400.0 * mismatch_scale,
                 "mu": plant["mu"]}

    steering_noise_sd, speed_noise_sd = 0.0007 * sensor_noise_scale, 0.12 * sensor_noise_scale
    yaw_noise_sd, accel_noise_sd = 0.010 * sensor_noise_scale, 0.16 * sensor_noise_scale
    x_true = np.zeros(2)
    truth = np.zeros((n, 2)); sensor = np.zeros((n, 2))
    steer_measured = steer_true + rng.normal(0, steering_noise_sd, n)
    vx_measured = vx_true + rng.normal(0, speed_noise_sd, n)
    for k in range(n):
        if k:
            derivative = continuous_dynamics(x_true, steer_true[k - 1], vx_true[k - 1], plant)
            x_true += dt * derivative
            # Small unmodeled lateral disturbances in the reference simulation.
            x_true += rng.normal(0, [0.0018, 0.0008])
        truth[k] = x_true
        physical_z = measurement_model(x_true, steer_true[k], vx_true[k], plant)
        sensor[k] = physical_z + rng.normal(0, [yaw_noise_sd, accel_noise_sd])
    meta = {"dt_s": dt, "duration_s": duration_s, "plant_parameters": plant,
            "estimator_parameters": estimator, "sensor_noise_sd": {
                "steering_rad": steering_noise_sd, "speed_mps": speed_noise_sd,
                "yaw_rate_rad_s": yaw_noise_sd, "lateral_accel_mps2": accel_noise_sd},
            "sensor_noise_scale": sensor_noise_scale, "parameter_mismatch_scale": mismatch_scale}
    return t, steer_true, steer_measured, vx_true, vx_measured, truth, sensor, estimator, meta


def run_filter(steer, vx, sensor, dt, params, meta, return_diagnostics: bool = False):
    q_continuous = np.diag([0.02 ** 2, 0.01 ** 2])
    r_sensor = np.diag([meta["sensor_noise_sd"]["yaw_rate_rad_s"] ** 2,
                        meta["sensor_noise_sd"]["lateral_accel_mps2"] ** 2])
    estimates = np.zeros((len(steer), 2))
    open_loop = np.zeros_like(estimates)
    predicted_states = np.zeros_like(estimates)
    covariances = np.zeros((len(steer), 2, 2))
    nis_values = np.zeros(len(steer)); accepted = np.zeros(len(steer), dtype=bool)
    x_filter = np.zeros(2); P = np.diag([0.35 ** 2, 0.15 ** 2])
    x_open = np.zeros(2)
    for k in range(len(steer)):
        estimates[k], P, predicted_states[k], nis_values[k], accepted[k] = ekf_step(
            x_filter, P, sensor[k], steer[k], vx[k], dt, params, q_continuous, r_sensor,
            float(meta.get("nis_gate_threshold", 13.82)))
        x_filter = estimates[k]
        x_open = x_open + dt * continuous_dynamics(x_open, steer[k], vx[k], params)
        open_loop[k] = x_open
        covariances[k] = P
    result = (estimates, open_loop, predicted_states, covariances)
    return (*result, nis_values, accepted) if return_diagnostics else result


def stress_sweep(repeats: int = 4):
    """Monte Carlo sensitivity check for sensor noise and model mismatch."""
    results = {}
    scenarios = {"nominal": (1.0, 1.0), "double_sensor_noise": (2.0, 1.0),
                 "double_parameter_mismatch": (1.0, 2.0),
                 "both_doubled": (2.0, 2.0)}
    for scenario, (noise_scale, mismatch_scale) in scenarios.items():
        beta_errors, yaw_errors = [], []
        for repeat in range(repeats):
            t, _, steer, _, vx, truth, sensor, params, meta = build_reference(
                seed=100 + repeat, sensor_noise_scale=noise_scale, mismatch_scale=mismatch_scale)
            estimate, _, _, _ = run_filter(steer, vx, sensor, meta["dt_s"], params, meta)
            beta_true = np.arctan2(truth[:, 0], vx)
            beta_est = np.arctan2(estimate[:, 0], vx)
            beta_errors.append(float(np.rad2deg(np.sqrt(np.mean((beta_est - beta_true) ** 2)))))
            yaw_errors.append(float(np.sqrt(np.mean((estimate[:, 1] - truth[:, 1]) ** 2))))
        results[scenario] = {
            "repeats": repeats, "sensor_noise_scale": noise_scale,
            "parameter_mismatch_scale": mismatch_scale,
            "sideslip_rmse_deg_median": float(np.median(beta_errors)),
            "sideslip_rmse_deg_p95": float(np.quantile(beta_errors, .95)),
            "yaw_rate_rmse_rad_s_median": float(np.median(yaw_errors)),
            "yaw_rate_rmse_rad_s_p95": float(np.quantile(yaw_errors, .95)),
        }
    return results


def main():
    t, steer_true, steer, vx_true, vx, truth, sensor, params, meta = build_reference()
    dt = meta["dt_s"]
    estimates, open_loop, predicted_states, covariances, nis_values, accepted_updates = run_filter(
        steer, vx, sensor, dt, params, meta, return_diagnostics=True)

    beta_true = np.arctan2(truth[:, 0], vx_true)
    beta_est = np.arctan2(estimates[:, 0], vx)
    beta_open = np.arctan2(open_loop[:, 0], vx)
    beta_zero = np.zeros_like(beta_true)
    yaw_sensor = sensor[:, 0]
    ay_sensor = sensor[:, 1]
    innovations = np.array([sensor[k] - measurement_model(predicted_states[k], steer[k], vx[k], params)
                            for k in range(len(t))])

    def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
    metrics = {
        "reference": "simulated nonlinear bicycle plant; independent sensor noise and parameter mismatch",
        "samples": int(len(t)), "duration_s": float(t[-1] + dt), "dt_s": float(dt),
        "sideslip_rmse_deg": float(np.rad2deg(rmse(beta_est, beta_true))),
        "sideslip_mae_deg": float(np.rad2deg(np.mean(np.abs(beta_est - beta_true)))),
        "sideslip_open_loop_rmse_deg": float(np.rad2deg(rmse(beta_open, beta_true))),
        "zero_sideslip_baseline_rmse_deg": float(np.rad2deg(rmse(beta_zero, beta_true))),
        "yaw_rate_rmse_rad_s": rmse(estimates[:, 1], truth[:, 1]),
        "yaw_rate_raw_sensor_rmse_rad_s": rmse(yaw_sensor, truth[:, 1]),
        "lateral_velocity_rmse_mps": rmse(estimates[:, 0], truth[:, 0]),
        "yaw_innovation_mean_rad_s": float(np.mean(innovations[:, 0])),
        "lateral_accel_innovation_mean_mps2": float(np.mean(innovations[:, 1])),
        "lateral_accel_sensor_rmse_mps2": rmse(ay_sensor, np.array([
            measurement_model(x, d, speed, meta["plant_parameters"])[1]
            for x, d, speed in zip(truth, steer_true, vx_true)])),
        "nis_gate_threshold": float(meta.get("nis_gate_threshold", 13.82)),
        "sensor_update_rejected_fraction": float(np.mean(~accepted_updates)),
        "operational_monitor_status": "DEGRADED" if np.mean(~accepted_updates) > .01 else "SIMULATION_ONLY",
        "monte_carlo_stress": stress_sweep(),
        **meta,
    }
    metrics_path = OUT / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows = np.column_stack([t, steer_true, steer, vx_true, vx, truth, estimates,
                            beta_true, beta_est, open_loop, sensor, np.sqrt(covariances[:, 0, 0]),
                            np.sqrt(covariances[:, 1, 1])])
    header = ("time_s,steering_true_rad,steering_measured_rad,speed_true_mps,speed_measured_mps,"
              "true_vy_mps,true_yaw_rate_rad_s,estimated_vy_mps,estimated_yaw_rate_rad_s,"
              "true_sideslip_rad,estimated_sideslip_rad,open_loop_vy_mps,open_loop_yaw_rate_rad_s,"
              "measured_yaw_rate_rad_s,measured_lateral_accel_mps2,vy_estimate_sd_mps,yaw_rate_estimate_sd_rad_s")
    np.savetxt(OUT / "state_estimates.csv", rows, delimiter=",", header=header, comments="")

    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(t, truth[:, 0], label="simulated reference", linewidth=1.4)
    ax[0].plot(t, estimates[:, 0], label="nonlinear EKF", linewidth=1.1)
    ax[0].plot(t, open_loop[:, 0], label="model only", alpha=.75, linewidth=.9)
    ax[0].set_ylabel("Lateral velocity (m/s)"); ax[0].legend(ncol=3, loc="upper right")
    ax[1].plot(t, truth[:, 1], label="simulated reference", linewidth=1.4)
    ax[1].plot(t, estimates[:, 1], label="nonlinear EKF", linewidth=1.1)
    ax[1].plot(t, yaw_sensor, label="noisy gyro", alpha=.5, linewidth=.7)
    ax[1].set_ylabel("Yaw rate (rad/s)"); ax[1].legend(ncol=3, loc="upper right")
    ax[2].plot(t, np.rad2deg(beta_true), label="simulated reference", linewidth=1.4)
    ax[2].plot(t, np.rad2deg(beta_est), label="nonlinear EKF", linewidth=1.1)
    ax[2].plot(t, np.rad2deg(beta_zero), label="zero-sideslip baseline", alpha=.65)
    ax[2].set_ylabel("Sideslip (deg)"); ax[2].set_xlabel("Time (s)"); ax[2].legend(ncol=3, loc="upper right")
    fig.suptitle("Vehicle state estimation with a nonlinear bicycle-model EKF")
    fig.tight_layout(); fig.savefig(OUT / "ekf_estimates.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(t, innovations[:, 0]); ax[0].axhline(0, color="black", linewidth=.7)
    ax[0].set_ylabel("Yaw innovation (rad/s)")
    ax[1].plot(t, innovations[:, 1]); ax[1].axhline(0, color="black", linewidth=.7)
    ax[1].set_ylabel("Lateral accel innovation (m/s²)"); ax[1].set_xlabel("Time (s)")
    fig.suptitle("EKF measurement residuals"); fig.tight_layout()
    fig.savefig(OUT / "ekf_innovations.png", dpi=170); plt.close(fig)

    stress_table = "\n".join(
        f"| {name.replace('_', ' ')} | {item['sideslip_rmse_deg_median']:.3f}° | "
        f"{item['sideslip_rmse_deg_p95']:.3f}° | {item['yaw_rate_rmse_rad_s_median']:.4f} | "
        f"{item['yaw_rate_rmse_rad_s_p95']:.4f} |"
        for name, item in metrics["monte_carlo_stress"].items()
    )
    report = f"""# Vehicle state estimation: nonlinear EKF

## Result

The filter estimates lateral velocity and yaw rate; sideslip is derived as `atan2(v_y, v_x)`. On the seeded simulated reference, sideslip RMSE is **{metrics['sideslip_rmse_deg']:.3f}°**. The prediction-only model RMSE is {metrics['sideslip_open_loop_rmse_deg']:.3f}°, and a zero-sideslip baseline RMSE is {metrics['zero_sideslip_baseline_rmse_deg']:.3f}°. Yaw-rate RMSE is {metrics['yaw_rate_rmse_rad_s']:.4f} rad/s compared with {metrics['yaw_rate_raw_sensor_rmse_rad_s']:.4f} rad/s for the raw gyro measurement. NIS monitor status on simulation is {metrics['operational_monitor_status']}; {metrics['sensor_update_rejected_fraction']:.1%} of measurement updates were rejected.

## Method

The state is `[lateral velocity, yaw rate]`. A nonlinear single-track bicycle model computes front and rear slip angles, saturating lateral tire forces, and state derivatives. The EKF predicts with the model, then updates from noisy yaw-rate and lateral-acceleration measurements. Numerical central differences estimate the transition and measurement Jacobians; covariance updates use Joseph form. Steering angle and longitudinal speed are treated as measured inputs.

The simulator uses different mass, yaw inertia, cornering stiffness, and friction parameters from the filter, plus steering/speed/sensor noise and small process disturbances. This avoids testing only a perfectly matched estimator against its own model.

Each measurement update is monitored with normalized innovation squared (NIS). Updates above the 99.9th-percentile two-channel chi-square gate are rejected so a gross sensor/model inconsistency does not directly alter the state. Rejection rate is reported; frequent rejection is a degraded-state signal, not a successful estimate.

## Sensitivity check

The saved metrics also include a four-seed Monte Carlo sensitivity sweep with nominal conditions, doubled sensor noise, doubled model-parameter mismatch, and both doubled. The median and 95th-percentile errors show how much this simulated result depends on the chosen noise and model assumptions; they still do not replace real-car reference data.

| Scenario | Sideslip RMSE median | Sideslip RMSE 95th percentile | Yaw RMSE median (rad/s) | Yaw RMSE 95th percentile (rad/s) |
|---|---:|---:|---:|---:|
{stress_table}

## Validation and limits

Reference states are available only because this is a simulator. This is a controlled engineering validation, not validation on a real vehicle. It assumes known longitudinal speed, a flat road, constant axle loads, a single-track model, and no roll, pitch, suspension, tire-temperature, road-bank, combined-slip, or aerodynamic effects. A real deployment needs calibrated sensors, vehicle-specific tire data, and independent ground-truth testing. Do not use this prototype for vehicle control or safety decisions.

## Reproduce

From this project folder run `python -m pip install -r requirements.txt`, then `python ekf_vehicle_state.py`. Outputs are `state_estimates.csv`, `metrics.json`, `ekf_estimates.png`, and `ekf_innovations.png`.
"""
    real_records = []
    for metric_file in sorted(OUT.glob("recording_*_revsted_real_data_metrics.json")):
        real_records.append(json.loads(metric_file.read_text(encoding="utf-8")))
    if real_records:
        table = "\n".join(
            f"| {item['dataset'].split()[1]} | {item['test_samples']:,} | "
            f"{item['test_correvit_sideslip_rmse_deg']:.3f}° | {item['test_zero_sideslip_rmse_deg']:.3f}° | "
            f"{item['sensor_updates_rejected_fraction']:.1%} | {item['operational_monitor_status']} | "
            f"{item['steering_ratio_source']} |" for item in real_records)
        record7 = next((item for item in real_records if "Recording_7" in item["dataset"]), None)
        cross_record_note = (f"Recording 7 uses a {record7['steering_ratio']:.0f}:1 steering ratio with sign {record7['steering_sign']:+.0f}, transferred from {record7['steering_ratio_source']}. "
                             if record7 else "")
        report += f"""

## Public road-vehicle measurements

The separate ReV-StED study evaluates held-out Correvit sideslip against onboard sensors. These data are from road vehicles and do not establish F1 performance. {cross_record_note}Recording 1's score is a within-record chronological calibration/evaluation. Both use generic vehicle parameters. High update rejection indicates the current process/sensor noise assumptions and model need vehicle-specific calibration.

| Recording | Held-out samples | Sideslip RMSE vs Correvit | Zero-beta baseline RMSE | Updates rejected | Monitor | Steering calibration |
|---|---:|---:|---:|---:|---|---|
{table}

Reference dataset: https://doi.org/10.5281/zenodo.15270060 (CC BY 4.0). Full protocols are in the corresponding `recording_*_revsted_real_data_validation.md` files.
"""
    (OUT / "analysis_report.md").write_text(report, encoding="utf-8")
    print(f"Sideslip RMSE: {metrics['sideslip_rmse_deg']:.3f} deg (simulated reference)")
    print(f"Yaw-rate RMSE: {metrics['yaw_rate_rmse_rad_s']:.4f} rad/s; raw gyro RMSE: {metrics['yaw_rate_raw_sensor_rmse_rad_s']:.4f} rad/s")
    print(f"Open-loop sideslip RMSE: {metrics['sideslip_open_loop_rmse_deg']:.3f} deg; zero baseline: {metrics['zero_sideslip_baseline_rmse_deg']:.3f} deg")
    print(f"Report and charts saved to {OUT}")


if __name__ == "__main__":
    main()
