"""Run the ordered, cross-record ReV-StED validation suite.

Recording 1's first 60% is the only source for calibrating the steering-wheel
ratio. The ratio is then frozen for the remaining recordings. For each run,
only its final chronological 40% is scored. The dataset contains repeated
recordings from a research vehicle, so this is run-level validation, not
independent-vehicle validation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steering-ratio", type=float, default=22.0,
                        help="road-wheel ratio fixed from Recording 1's training segment")
    args = parser.parse_args()
    files = sorted(RAW.glob("Recording_*_ReVSTED.csv"),
                   key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        parser.error(f"No ReV-StED recordings found in {RAW}")
    if files[0].name != "Recording_1_ReVSTED.csv":
        parser.error("Recording_1_ReVSTED.csv is required as the calibration source")

    for path in files:
        cmd = [sys.executable, str(ROOT / "real_data_validation.py"),
               "--recording", str(path)]
        if path.name != "Recording_1_ReVSTED.csv":
            cmd += ["--steering-ratio", str(args.steering_ratio),
                    "--steering-sign", "1",
                    "--calibration-source", "Recording_1_training_segment"]
        print(f"Evaluating {path.name}...", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)

    results = []
    for path in files:
        metric_path = OUT / f"{path.stem.lower()}_real_data_metrics.json"
        metric = json.loads(metric_path.read_text(encoding="utf-8"))
        results.append(metric)
    cross = [item for item in results if "Recording_1_" not in item["dataset"]]
    if not cross:
        raise RuntimeError("Need at least one recording beyond Recording 1 for cross-record evaluation")
    n = sum(item["test_samples"] for item in cross)
    weighted_rmse = lambda key: (sum(item[key] ** 2 * item["test_samples"] for item in cross) / n) ** 0.5
    weighted_mean = lambda key: sum(item[key] * item["test_samples"] for item in cross) / n
    summary = {
        "dataset": "ReV-StED ordered cross-record suite",
        "calibration_source": "Recording 1 chronological first 60%",
        "fixed_steering_ratio_for_other_recordings": args.steering_ratio,
        "recording_count": len(results),
        "cross_recording_count_excluding_calibration_recording": len(cross),
        "cross_record_test_samples": n,
        "test_split": "final chronological 40% per recording after the project speed/time filter",
        "cross_record_weighted_sideslip_rmse_deg": weighted_rmse("test_correvit_sideslip_rmse_deg"),
        "cross_record_weighted_sideslip_mae_deg": weighted_mean("test_correvit_sideslip_mae_deg"),
        "cross_record_weighted_zero_baseline_rmse_deg": weighted_rmse("test_zero_sideslip_rmse_deg"),
        "cross_record_weighted_update_rejection_fraction": weighted_mean("sensor_updates_rejected_fraction"),
        "max_consecutive_rejected_updates": max(item["longest_consecutive_rejected_updates"] for item in cross),
        "recordings": [{
            "dataset": item["dataset"],
            "test_samples": item["test_samples"],
            "rmse_deg": item["test_correvit_sideslip_rmse_deg"],
            "mae_deg": item["test_correvit_sideslip_mae_deg"],
            "zero_baseline_rmse_deg": item["test_zero_sideslip_rmse_deg"],
            "rejected_fraction": item["sensor_updates_rejected_fraction"],
            "longest_rejection_run_samples": item["longest_consecutive_rejected_updates"],
        } for item in results],
        "operational_status": "NO_GO",
        "interpretation": "Repeated-run evidence from one ReV-StED research-vehicle context. It is not independent-vehicle or F1-car validation.",
    }
    (OUT / "revsted_cross_record_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# ReV-StED ordered cross-record validation",
        "",
        f"The suite evaluated {len(results)} recordings. Recording 1's first 60% supplied the steering-ratio calibration; the ratio was then fixed at {args.steering_ratio:g} for other recordings. Each score uses the final chronological 40% of that run.",
        "",
        "| Recording | Test samples | Sideslip RMSE (deg) | Zero baseline RMSE (deg) | NIS updates rejected | Longest rejection run |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        name = item["dataset"].split("ReV-StED ", 1)[-1].split(" (", 1)[0]
        lines.append(f"| {name} | {item['test_samples']} | {item['test_correvit_sideslip_rmse_deg']:.3f} | {item['test_zero_sideslip_rmse_deg']:.3f} | {item['sensor_updates_rejected_fraction']:.1%} | {item['longest_consecutive_rejected_updates']} |")
    lines += [
        "",
        f"Across recordings 2 onward, weighted sideslip RMSE is **{summary['cross_record_weighted_sideslip_rmse_deg']:.3f}°** versus **{summary['cross_record_weighted_zero_baseline_rmse_deg']:.3f}°** for the zero-sideslip baseline. Weighted NIS rejection is **{summary['cross_record_weighted_update_rejection_fraction']:.1%}**.",
        "",
        "## Interpretation",
        "",
        "This is held-out repeated-run validation after transferring a calibration from Recording 1. The public recordings share one research-vehicle context, so the result does not measure generalization across vehicles. A lower sideslip RMSE than the zero baseline is not sufficient for use when the innovation monitor rejects many sensor updates. The result remains **NO-GO** for an operational estimator.",
        "",
        "The metrics and complete per-record results are in `revsted_cross_record_summary.json` and each `recording_N_revsted_real_data_metrics.json` file.",
    ]
    (OUT / "revsted_cross_record_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cross-record weighted RMSE {summary['cross_record_weighted_sideslip_rmse_deg']:.3f}°; NIS rejection {summary['cross_record_weighted_update_rejection_fraction']:.1%}")
    print(f"Report: {OUT / 'revsted_cross_record_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
