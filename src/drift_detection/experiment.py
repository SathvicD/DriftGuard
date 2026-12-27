"""Reproduce a synthetic drift benchmark without loading or replacing project artifacts."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.drift_detection.scenarios import SCENARIOS, EXTENDED_SCENARIOS, distances, generate_scenario, synthetic_taxi
from src.train_taxi import FEATURES, make_model

ROOT = Path(__file__).resolve().parents[2]


def run(seed=42, n=1000, calibration_runs=100, trials=20, *,
        weight=8.0, extended=False, joint=False):
    for name, value, minimum in (("seed", seed, 0), ("n", n, 20),
                                 ("calibration_runs", calibration_runs, 20), ("trials", trials, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    rng = np.random.default_rng(seed)
    # Independent fitting/reference/calibration/evaluation samples; the original taxi data is never read.
    training = synthetic_taxi(10000, rng)
    model = make_model().fit(training[FEATURES], training["fare_amount"])
    reference = synthetic_taxi(5 * n, rng)
    calibration = pd.DataFrame([distances(reference, synthetic_taxi(n, rng))
                                for _ in range(calibration_runs)])
    # Empirical 99th percentile feature thresholds for this synthetic distribution and sample size only.
    thresholds = calibration.quantile(.99, interpolation="higher")
    if joint:
        # Learn scale on the first calibration set, then calibrate the maximum
        # normalized score on a separate set of normal windows.
        scale = thresholds.clip(lower=1e-12)
        joint_cal = pd.DataFrame([distances(reference, synthetic_taxi(n, rng))
                                  for _ in range(calibration_runs)])
        joint_cutoff = float((joint_cal / scale).max(axis=1).quantile(.95, interpolation="higher"))
        thresholds = scale * joint_cutoff
    rows = []
    for trial in range(1, trials + 1):
        pool = synthetic_taxi(6 * n, rng)
        draw_seed = int(rng.integers(0, 2**32))
        for scenario in (EXTENDED_SCENARIOS if extended else SCENARIOS):
            current = generate_scenario(pool, scenario, n, draw_seed, weight=weight)
            scores = distances(reference, current)
            flagged = [k for k, v in scores.items() if v > thresholds[k]]
            prediction = model.predict(current[FEATURES])
            actual = current["fare_amount"]
            rows.append(dict(trial=trial, scenario=scenario, n=n, **scores,
                             flagged_features=";".join(flagged), input_alert=bool(flagged),
                             mae=mean_absolute_error(actual, prediction),
                             rmse=mean_squared_error(actual, prediction)**.5))
    details = pd.DataFrame(rows)
    summary = details.groupby("scenario", sort=False).agg(
        trials=("trial", "count"), input_alert_rate=("input_alert", "mean"),
        mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean")).reset_index()
    metadata = dict(seed=seed, window_size=n, calibration_runs=calibration_runs, trials=trials,
                    reference_size=len(reference), synthetic_training_size=len(training),
                    thresholds=thresholds.to_dict(), calibration_quantile=.99,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__)
    if extended or joint or weight != 8.0:
        metadata.update(weight=weight, extended=extended, joint=joint)
    if joint:
        metadata.update(joint_quantile=.95, joint_cutoff=joint_cutoff,
                        joint_calibration_runs=calibration_runs, scale=scale.to_dict())
    return details, summary, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=1000)
    parser.add_argument("--calibration-runs", type=int, default=100)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "controlled_drift")
    args = parser.parse_args()
    details, summary, metadata = run(args.seed, args.window_size, args.calibration_runs, args.trials)
    args.output.mkdir(parents=True, exist_ok=True)
    details.to_csv(args.output / "trials.csv", index=False, float_format="%.8f")
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.8f")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
