"""Offline nearest-prior comparison of descriptive replay vectors.
Equal-weight distances are not evidence of recurring drift or cause.
Only compare windows produced with the same reference and metric schema.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from src.feature_schema import METRICS as METRIC_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
METRICS = list(METRIC_SCHEMA)
OUTPUT_COLS = ["window", "n", "start", "end", "nearest_prior", "distance"]

def compare(windows, min_n=5000):
    """Find the closest eligible earlier vector by root mean square distance."""
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 1:
        raise ValueError("min_n must be a positive integer")
    required = ["window", "n", "start", "end"] + METRICS
    missing = set(required) - set(windows.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    d = windows[required].copy()
    d["start"] = pd.to_datetime(d["start"], errors="raise")
    d["end"] = pd.to_datetime(d["end"], errors="raise")
    counts = pd.to_numeric(d["n"], errors="raise").to_numpy(dtype=float)
    ids = pd.to_numeric(d["window"], errors="raise").to_numpy(dtype=float)
    values = d[METRICS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(counts).all() or np.any(counts < 1) or np.any(counts != np.floor(counts)):
        raise ValueError("n must contain positive integers")
    if not np.isfinite(ids).all() or np.any(ids < 1) or np.any(ids != np.floor(ids)) or np.any(np.diff(ids) <= 0):
        raise ValueError("window IDs must be positive and strictly increasing")
    if d[["start", "end"]].isna().any().any() or (d["end"] < d["start"]).any():
        raise ValueError("window times must be present and ordered")
    starts, ends = d["start"].to_numpy()[1:], d["end"].to_numpy()[:-1]
    # Older reports lacked eligibility and could share a boundary timestamp.
    overlap = starts <= ends if "eligible" in windows else starts < ends
    if np.any(overlap):
        raise ValueError("windows must be in chronological order without overlap")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("metric distances must be finite and in [0, 1]")
    d["window"] = ids.astype(int)
    d["n"] = counts.astype(int)
    eligible = counts >= min_n
    if "eligible" in windows:
        flags = windows["eligible"].astype(str).str.lower()
        if not flags.isin(["true", "false"]).all():
            raise ValueError("eligible must contain boolean values")
        eligible &= flags.eq("true").to_numpy()
    d = d.loc[eligible].reset_index(drop=True)
    vectors = values[eligible]
    rows = []
    for i in range(len(d)):
        row = d.loc[i, ["window", "n", "start", "end"]].to_dict()
        row.update(nearest_prior=None, distance=None)
        if i:
            distances = np.sqrt(np.mean((vectors[:i] - vectors[i]) ** 2, axis=1))
            j = int(np.argmin(distances))
            row["nearest_prior"] = int(d.loc[j, "window"])
            row["distance"] = float(distances[j])
        rows.append(row)
    return pd.DataFrame(rows, columns=OUTPUT_COLS)

def main():
    source = ROOT / "reports" / "validation_replay.csv"
    result = compare(pd.read_csv(source))
    output = ROOT / "reports" / "validation_nearest_prior.csv"
    result.to_csv(output, index=False)
    print(f"Offline nearest-prior comparison: {len(result)} eligible windows; saved {output}")

if __name__ == "__main__":
    main()
    