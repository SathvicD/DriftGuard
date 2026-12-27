"""Supplementary multi-seed synthetic benchmark; never loads the NYC artifacts."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.drift_detection.experiment import ROOT, run


def wilson(successes, total):
    """Descriptive nominal 95% Wilson interval for a binomial proportion."""
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    radius = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / denominator
    return max(0., center-radius), min(1., center+radius)


def study(seeds=(42, 43, 44), weights=(2., 4., 8.), n=1000, calibration_runs=100, trials=10):
    frames, metadata = [], []
    for seed in seeds:
        for weight in weights:
            detail, _, meta = run(seed, n, calibration_runs, trials,
                                  weight=weight, extended=True, joint=True)
            frames.append(detail.assign(seed=seed, weight=weight))
            metadata.append(meta)
    details = pd.concat(frames, ignore_index=True)
    summary = details.groupby(["weight", "scenario"], sort=False).agg(
        trials=("trial", "count"), alerts=("input_alert", "sum"),
        input_alert_rate=("input_alert", "mean"), mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean")).reset_index()
    intervals = [wilson(k, n) for k, n in zip(summary.alerts, summary.trials)]
    summary["wilson_low"], summary["wilson_high"] = zip(*intervals)
    return details, summary, dict(
        design="Empirical 95th percentile of maximum normalized feature score on independent normal calibration windows.",
        limitations="Intervals are descriptive only: trials share a reference within seed, paired scenarios and weights reuse draws; no production guarantee.",
        runs=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "drift_robustness")
    args = parser.parse_args()
    details, summary, metadata = study()
    args.output.mkdir(parents=True, exist_ok=True)
    # Store complete per-trial data so summaries can be independently audited.
    details.to_csv(args.output / "trials.csv", index=False, float_format="%.8f")
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.8f")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
