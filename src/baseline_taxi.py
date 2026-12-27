# Provisional pickup-time baseline; validation only, not a production model.
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
train = data.loc[data["split"] == "train"]; valid = data.loc[data["split"] == "validation"]
assert len(train) > 0 and len(valid) > 0, "Empty train or validation split"
features = ["PULocationID", "passenger_count", "pickup_hour"]
model = DummyRegressor(strategy="mean").fit(train[features], train["fare_amount"])
pred = model.predict(valid[features])
mae = mean_absolute_error(valid["fare_amount"], pred); rmse = mean_squared_error(valid["fare_amount"], pred) ** .5
report = f"Provisional mean-fare baseline (predicts training mean; ignores input features)\nTrain rows: {len(train)}; validation rows: {len(valid)}\n"
report += f"Constant prediction: ${pred[0]:.2f}\nValidation MAE: ${mae:.2f}\nValidation RMSE: ${rmse:.2f}\n"
report += "Test split was not evaluated. Results are only a naive comparator on a short, biased provisional sample; see preparation.txt.\n"
(ROOT / "reports" / "baseline_validation.txt").write_text(report, encoding="utf-8"); print(report)