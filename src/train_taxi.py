"""Provisional post-trip fare model; not suitable for deployment."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from src.feature_schema import NUMERIC as NUMERIC_SCHEMA, CATEGORICAL as CATEGORICAL_SCHEMA
else:  # Preserve python src/train_taxi.py as well as module execution.
    from feature_schema import NUMERIC as NUMERIC_SCHEMA, CATEGORICAL as CATEGORICAL_SCHEMA

NUMERIC = list(NUMERIC_SCHEMA)
CATEGORICAL = list(CATEGORICAL_SCHEMA)
FEATURES = NUMERIC + CATEGORICAL

def make_model():
    preprocessor = ColumnTransformer([("numeric", StandardScaler(), NUMERIC), ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("features", preprocessor), ("model", Ridge(alpha=10.0, solver="lsqr"))])

def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "taxi_provisional.csv")
    train = data.loc[data["split"] == "train"].copy()
    val = data.loc[data["split"] == "validation"].copy()
    assert len(train) > 0 and len(val) > 0
    assert pd.to_datetime(train["tpep_pickup_datetime"]).max() < pd.to_datetime(val["tpep_pickup_datetime"]).min()
    assert np.isfinite(train[FEATURES + ["fare_amount"]].to_numpy(dtype=float)).all()
    assert np.isfinite(val[FEATURES + ["fare_amount"]].to_numpy(dtype=float)).all()
    model = make_model()
    model.fit(train[FEATURES], train["fare_amount"])
    pred = model.predict(val[FEATURES])
    baseline = np.full(len(val), train["fare_amount"].mean())
    lines = ["Provisional Ridge post-trip fare model: chronological validation only"]
    lines.append(f"Train rows: {len(train)}; validation rows: {len(val)}")
    lines.append(f"Features: {', '.join(FEATURES)}")
    lines.append(f"Ridge MAE: ${mean_absolute_error(val['fare_amount'], pred):.2f}")
    lines.append(f"Ridge RMSE: ${np.sqrt(mean_squared_error(val['fare_amount'], pred)):.2f}")
    lines.append(f"Ridge median absolute error: ${median_absolute_error(val['fare_amount'], pred):.2f}")
    lines.append(f"Negative predictions: {(pred < 0).sum()}")
    lines.append(f"Mean comparator MAE: ${mean_absolute_error(val['fare_amount'], baseline):.2f}")
    lines.append(f"Mean comparator RMSE: ${np.sqrt(mean_squared_error(val['fare_amount'], baseline)):.2f}")
    lines.append("Actual distance and drop-off zone may not be available at pickup.")
    lines.append("Short, biased sample; outliers remain. Not deployment-ready. Test split untouched.")
    report = "\n".join(lines) + "\n"
    (ROOT / "reports" / "ridge_validation.txt").write_text(report, encoding="utf-8")
    joblib.dump(model, ROOT / "models" / "taxi_ridge_provisional.joblib")
    print(report)

if __name__ == "__main__":
    main()
    