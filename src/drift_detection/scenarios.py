"""Deterministic, controlled taxi-like drift experiments (not production data)."""
import numpy as np
import pandas as pd

from src.feature_schema import NUMERIC, CATEGORICAL, FEATURES
from src.drift_detection.batch_compare import numeric_ks, categorical_tv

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


EXTENDED_SCENARIOS = SCENARIOS + ("location_shift",)


def generate_scenario(pool, scenario, n, seed=42, *, weight=8.0):
    """Draw without replacement; covariate shifts retain original feature-label pairs.

    Concept shift adds a simulated $8 pricing change to the identical normal sample.
    """
    if scenario not in EXTENDED_SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= len(pool):
        raise ValueError("n must be a positive integer no larger than the pool")
    if not set(FEATURES + ("fare_amount",)).issubset(pool.columns):
        raise ValueError("pool missing required columns")
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight) or not 1 < weight <= 100:
        raise ValueError("weight must be finite and in (1, 100]")
    if not np.isfinite(pool[list(FEATURES) + ["fare_amount"]].to_numpy(dtype=float)).all():
        raise ValueError("pool must contain finite numeric taxi features and labels")
    weights = np.ones(len(pool))
    targets = []
    if scenario in ("distance_shift", "multi_feature_shift"):
        targets.append(pool["trip_distance"].to_numpy() >= 5)
    if scenario in ("passenger_shift", "multi_feature_shift"):
        targets.append(pool["passenger_count"].to_numpy() >= 2)
    if scenario == "location_shift":
        targets.append(pool["PULocationID"].to_numpy() <= 5)
    if targets and n == len(pool):
        raise ValueError("covariate shift requires n smaller than the pool")
    for target in targets:
        if target.all() or not target.any():
            raise ValueError("pool lacks variation in a targeted feature")
        weights *= np.where(target, weight, 1.)
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(pool), n, replace=False, p=weights / weights.sum())
    # A random weighted draw is not guaranteed to increase the desired prevalence.
    # Fail explicitly rather than mislabel a weak or reversed draw as controlled drift.
    if any(target[indices].mean() <= target.mean() for target in targets):
        raise ValueError("draw did not increase targeted prevalence; use a larger window or stronger weight")
    result = pool.iloc[indices].copy().reset_index(drop=True)
    if scenario == "concept_shift":
        result["fare_amount"] += 8.
    return result


def distances(reference, current):
    return {**{"ks_" + c: numeric_ks(reference[c], current[c]) for c in NUMERIC},
            **{"tv_" + c: categorical_tv(reference[c], current[c]) for c in CATEGORICAL}}
