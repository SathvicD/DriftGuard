"""Audit the provisional NYC Open Data Yellow Taxi CSV without changing it."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "2025_Yellow_Taxi_Trip_Data_20261226.csv"
df = pd.read_csv(SOURCE, low_memory=False)
pickup = pd.to_datetime(df["tpep_pickup_datetime"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
fields = ["passenger_count", "trip_distance", "PULocationID", "DOLocationID", "fare_amount"]
numeric = df[fields].apply(pd.to_numeric, errors="coerce")
report = []
report.append("Provisional NYC Open Data 2025 Yellow Taxi export; pickup query Jan 1 to Jan 3, 2025.")
report.append(f"Source: {SOURCE.name}; rows: {len(df):,}; columns: {len(df.columns)}")
report.append(f"Pickup range: {pickup.min()} to {pickup.max()}; unparseable: {pickup.isna().sum():,}")
report.append(f"Exact duplicate rows (not removed): {df.duplicated().sum():,}")
report.append("\nColumns and inferred types:\n" + df.dtypes.to_string())
report.append("\nMissing values per column:\n" + df.isna().sum().to_string())
report.append("\nSelected numeric fields (including outliers):\n" + numeric.describe(percentiles=[0.01, 0.5, 0.95, 0.99]).to_string())
report.append("\nFirst 3 rows:\n" + df.head(3).to_string(index=False))
output = ROOT / "reports" / "raw_data_audit.txt"
output.write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))