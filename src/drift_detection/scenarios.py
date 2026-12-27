"""Deterministic, controlled taxi-like drift experiments (not production data)."""
import numpy as np
import pandas as pd

from src.streaming.replay import NUMERIC, CATEGORICAL
from src.drift_detection.batch_compare import numeric_ks, categorical_tv

FEATURES = NUMERIC + CATEGORICAL
SCENARIOS = ("normal", "distance_shift", "passenger_shift", "multi_feature_shift", "concept_shift")


def synthetic_taxi(n, rng):
    """Independent synthetic observations with known, simplified fare relationship."""
    distance = rng.gamma(2, 2, n) + 0.1
    passenger = rng.choice([1, 2, 3, 4], n, p=[.65, .23, .09, .03])
    pickup = rng.integers(1, 21, n)
    dropoff = rng.integers(1, 21, n)
    hour = rng.integers(0, 24, n)
    weekday = rng.integers(0, 7, n)
    fare = 3 + 2.7 * distance + .8 * passenger + .15 * hour + rng.normal(0, 1, n)
    return pd.DataFrame(dict(trip_distance=distance, passenger_count=passenger,
                             PULocationID=pickup, DOLocationID=dropoff,
                             pickup_hour=hour, pickup_weekday=weekday,
                             fare_amount=np.maximum(.01, fare)))


def generate_scenario(pool, scenario, n, seed=42):
    """Draw without replacement; covariate shifts retain original feature-label pairs.

    Concept shift adds a simulated $8 pricing change to the identical normal sample.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(pool):
        raise ValueError("n must be a positive integer no larger than the pool")
    if not set(FEATURES + ("fare_amount",)).issubset(pool.columns):
        raise ValueError("pool missing required columns")
    weights = np.ones(len(pool))
    if scenario in ("distance_shift", "multi_feature_shift"):
        weights *= np.where(pool["trip_distance"].to_numpy() >= 5, 8., 1.)
    if scenario in ("passenger_shift", "multi_feature_shift"):
        weights *= np.where(pool["passenger_count"].to_numpy() >= 2, 8., 1.)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(pool), n, replace=False, p=weights / weights.sum())
    result = pool.iloc[indices].copy().reset_index(drop=True)
    if scenario == "concept_shift":
        result["fare_amount"] += 8.
    return result


def distances(reference, current):
    return {**{"ks_" + c: numeric_ks(reference[c], current[c]) for c in NUMERIC},
            **{"tv_" + c: categorical_tv(reference[c], current[c]) for c in CATEGORICAL}}
