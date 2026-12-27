"""Build a provisional cleaned taxi sample and chronological splits."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "2025_Yellow_Taxi_Trip_Data_20261226.csv"
data = pd.read_csv(SOURCE, low_memory=False)
raw_count = len(data)
cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance"]
cols += ["PULocationID", "DOLocationID", "fare_amount"]
data = data[cols].copy()
data[cols[:2]] = data[cols[:2]].apply(lambda s: pd.to_datetime(s, format="%m/%d/%Y %I:%M:%S %p", errors="coerce"))
data[cols[2:]] = data[cols[2:]].apply(pd.to_numeric, errors="coerce")
valid = data.notna().all(axis=1)
valid &= data["tpep_dropoff_datetime"] > data["tpep_pickup_datetime"]
valid &= data["passenger_count"].between(1, 6)
valid &= (data["trip_distance"] > 0) & (data["fare_amount"] > 0)
valid &= data["PULocationID"].between(1, 263) & data["DOLocationID"].between(1, 263)
data = data.loc[valid].copy()
clean_count = len(data)
assert clean_count >= 3, "Not enough valid records"
data = data.sample(n=min(100000, clean_count), random_state=42)
data = data.sort_values("tpep_pickup_datetime").reset_index(drop=True)
t1 = data.loc[int(len(data) * 0.70), "tpep_pickup_datetime"]
t2 = data.loc[int(len(data) * 0.85), "tpep_pickup_datetime"]
assert t1 < t2, "Split boundaries must be distinct"
data["split"] = "test"
data.loc[data["tpep_pickup_datetime"] < t2, "split"] = "validation"
data.loc[data["tpep_pickup_datetime"] < t1, "split"] = "train"
data["pickup_hour"] = data["tpep_pickup_datetime"].dt.hour
data["pickup_weekday"] = data["tpep_pickup_datetime"].dt.day_of_week
data["is_weekend"] = data["pickup_weekday"] >= 5
data = data.drop(columns="tpep_dropoff_datetime")
assert set(data["split"]) == {"train", "validation", "test"}
data.to_csv(ROOT / "data" / "processed" / "taxi_provisional.csv", index=False)
summary = data.groupby("split")["tpep_pickup_datetime"].agg(["size", "min", "max"])
report = f"Provisional NYC Open Data taxi sample\nRaw: {raw_count:,}; valid: {clean_count:,}; sample: {len(data):,}\n"
report += "Filters: complete selected fields; dropoff after pickup; passengers 1-6; positive distance and fare; zone IDs 1-263.\n"
report += "Sample without replacement, seed 42. Timestamp boundaries keep equal pickup times in the same split.\n" + summary.to_string() + "\n"
report += "Only about two days around New Year; not representative for long-term drift. Missing passenger rows are excluded, potentially biasing the sample.\n"
report += "Distance and dropoff zone may be unavailable at prediction time; define the prediction point before modeling. Extreme positive outliers remain.\n"
report += "\nSample numeric summary:\n" + data[["fare_amount", "trip_distance", "passenger_count"]].describe().to_string() + "\n"
report += "\nSource: NYC Open Data, 2025 Yellow Taxi Trip Data; pickup query Jan 1 00:00 through Jan 3 00:00, 2025 inclusive. No weekend trips in this sample.\n"
(ROOT / "reports" / "preparation.txt").write_text(report, encoding="utf-8")
print(report)