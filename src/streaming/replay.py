"""Offline chronological replay; not a live stream or alerting service."""
from pathlib import Path
import pandas as pd
from src.drift_detection.batch_compare import numeric_ks, categorical_tv
from src.feature_schema import NUMERIC, CATEGORICAL

ROOT = Path(__file__).resolve().parents[2]

def chronological_windows(reference, current, window_size=5000, min_window_size=None):
    """Keep equal timestamps together and merge a short tail into its predecessor.

    When the entire sample is smaller than the minimum, retain it for audit
    purposes; callers must not treat that window as an eligible observation.
    """
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    minimum = window_size if min_window_size is None else min_window_size
    if isinstance(minimum, bool) or not isinstance(minimum, int) or not 1 <= minimum <= window_size:
        raise ValueError("min_window_size must be an integer in [1, window_size]")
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
    times = cur["tpep_pickup_datetime"]
    spans = []
    start = 0
    while start < len(cur):
        end = min(start + window_size, len(cur))
        while end < len(cur) and times.iloc[end] == times.iloc[end - 1]:
            end += 1
        spans.append((start, end))
        start = end
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < minimum:
        start, _ = spans[-2]
        spans[-2:] = [(start, spans[-1][1])]
    return [cur.iloc[start:end] for start, end in spans], minimum


def replay(reference, current, window_size=5000, min_window_size=None):
    windows, minimum = chronological_windows(reference, current, window_size, min_window_size)
    return describe_windows(reference, windows, minimum)


def describe_windows(reference, windows, minimum):
    """Describe an already validated chronological partition."""
    rows = []
    for window in windows:
        row = {"window": len(rows) + 1, "n": len(window), "eligible": len(window) >= minimum}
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
    