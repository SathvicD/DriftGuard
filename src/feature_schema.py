"""Shared ordered feature schema for the provisional post-trip model."""
NUMERIC = ("trip_distance", "passenger_count")
CATEGORICAL = ("PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday")
FEATURES = NUMERIC + CATEGORICAL
METRICS = tuple("ks_" + c for c in NUMERIC) + tuple("tv_" + c for c in CATEGORICAL)
