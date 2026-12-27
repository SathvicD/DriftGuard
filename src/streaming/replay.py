"""Offline chronological replay; not a live stream or alerting service."""
from pathlib import Path
import pandas as pd
from src.drift_detection.batch_compare import numeric_ks, categorical_tv

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ("trip_distance", "passenger_count")
CATEGORICAL = ("PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday")

def replay(reference, current, window_size=5000):
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    if reference.empty or current.empty:
        raise ValueError("reference and current must be nonempty")
    ref_time = pd.to_datetime(reference["tpep_pickup_datetime"], errors="raise")
    cur = current.copy()
    cur["tpep_pickup_datetime"] = pd.to_datetime(cur["tpep_pickup_datetime"], errors="raise")
    if ref_time.isna().any() or cur["tpep_pickup_datetime"].isna().any():
        raise ValueError("timestamps must not be missing")
    if ref_time.max() >= cur["tpep_pickup_datetime"].min():
        raise ValueError("reference must precede current")
    cur = cur.sort_values("tpep_pickup_datetime", kind="stable")
    rows = []
    for start in range(0, len(cur), window_size):
        window = cur.iloc[start:start + window_size]
        row = {"window": len(rows) + 1, "n": len(window)}
        row["start"] = window["tpep_pickup_datetime"].iloc[0]
        row["end"] = window["tpep_pickup_datetime"].iloc[-1]
        for col in NUMERIC:
            row["ks_" + col] = numeric_ks(reference[col], window[col])
        for col in CATEGORICAL:
            row["tv_" + col] = categorical_tv(reference[col], window[col])
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
    ref = data.loc[data["split"] == "train"]
    cur = data.loc[data["split"] == "validation"]
    result = replay(ref, cur)
    output = ROOT / "reports" / "validation_replay.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Offline descriptive replay: {len(result)} windows; saved {output}")

if __name__ == "__main__":
    main()
    