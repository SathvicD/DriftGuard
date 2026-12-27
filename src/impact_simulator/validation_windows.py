"""Offline validation error by window; not a causal drift-impact estimate."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.streaming.replay import chronological_windows, describe_windows
from src.train_taxi import FEATURES

ROOT = Path(__file__).resolve().parents[2]

def evaluate(reference, current, model, window_size=5000, min_window_size=None):
    windows, minimum = chronological_windows(reference, current, window_size, min_window_size)
    result = describe_windows(reference, windows, minimum)
    cur = pd.concat(windows)
    truth = pd.to_numeric(cur["fare_amount"], errors="raise").to_numpy(dtype=float)
    pred = np.asarray(model.predict(cur[FEATURES]), dtype=float)
    if pred.shape != truth.shape or not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("expected finite targets and one finite prediction per row")
    errors = pred - truth
    ends = np.cumsum(result["n"].to_numpy())
    chunks = np.split(errors, ends[:-1])
    result["mae"] = [float(np.mean(np.abs(e))) for e in chunks]
    result["rmse"] = [float(np.sqrt(np.mean(e ** 2))) for e in chunks]
    return result

def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
    ref = data.loc[data["split"] == "train"]
    cur = data.loc[data["split"] == "validation"]
    model = joblib.load(ROOT / "models" / "taxi_ridge_provisional.joblib")
    result = evaluate(ref, cur, model)
    output = ROOT / "reports" / "validation_window_errors.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Offline validation errors: {len(result)} windows; saved {output}")

if __name__ == "__main__":
    main()
    