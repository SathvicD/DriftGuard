# EDA of the provisional training split
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
train = data.loc[data["split"] == "train"].copy()
summary = train[["fare_amount", "trip_distance", "passenger_count", "pickup_hour"]].describe(percentiles=[.01, .5, .95, .99])
(ROOT / "reports" / "eda_train.txt").write_text("Provisional NYC taxi training split\n\n" + summary.to_string() + "\n\nSee preparation.txt for sample limitations.\n", encoding="utf-8")
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].hist(train.loc[train.fare_amount <= train.fare_amount.quantile(.99), "fare_amount"], bins=50, color="teal")
ax[1].hist(train.loc[train.trip_distance <= train.trip_distance.quantile(.99), "trip_distance"], bins=50, color="steelblue")
ax[0].set(title="Fare (up to p99)", xlabel="Fare ($)", ylabel="Trips"); ax[1].set(title="Distance (up to p99)", xlabel="Miles", ylabel="Trips")
fig.suptitle("Provisional NYC taxi: training split only"); fig.tight_layout(); fig.savefig(ROOT / "reports" / "eda_train.png", dpi=150); plt.close(fig)
