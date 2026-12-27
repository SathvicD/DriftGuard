"""Exploratory batch distribution comparison, not an alerting service."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]

def numeric_ks(reference, current):
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.ndim != 1 or cur.ndim != 1 or not ref.size or not cur.size: raise ValueError("expected nonempty 1D samples")
    if not np.isfinite(ref).all() or not np.isfinite(cur).all(): raise ValueError("nonfinite values")
    return float(ks_2samp(ref, cur).statistic)

def categorical_tv(reference, current):
    ref = pd.Series(reference)
    cur = pd.Series(current)
    if ref.empty or cur.empty or ref.isna().any() or cur.isna().any(): raise ValueError("empty or missing categories")
    a = ref.value_counts(normalize=True)
    b = cur.value_counts(normalize=True)
    categories = a.index.union(b.index)
    return float(0.5 * (a.reindex(categories, fill_value=0) - b.reindex(categories, fill_value=0)).abs().sum())

def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
    ref = data.loc[data["split"] == "train"]
    cur = data.loc[data["split"] == "validation"]
    assert pd.to_datetime(ref["tpep_pickup_datetime"]).max() < pd.to_datetime(cur["tpep_pickup_datetime"]).min()
    lines = ["Exploratory train vs validation distribution distances (0 to 1)", f"Reference rows: {len(ref)}; current rows: {len(cur)}"]
    for col in ["trip_distance", "passenger_count"]:
        lines.append(f"KS {col}: {numeric_ks(ref[col], cur[col]):.4f}")
    for col in ["PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday"]:
        lines.append(f"TV {col}: {categorical_tv(ref[col], cur[col]):.4f}")
    lines.append("KS is maximum empirical CDF gap; TV is half the sum of category proportion differences.")
    lines.append("Descriptive only: no thresholds, alerts or causal/long-term drift claims.")
    lines.append("Short New Year sample with selection bias and time-of-day differences; test split untouched.")
    report = "\n".join(lines) + "\n"
    (ROOT / "reports" / "batch_distribution_comparison.txt").write_text(report, encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
    