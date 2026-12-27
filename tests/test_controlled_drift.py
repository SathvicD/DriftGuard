import unittest
import numpy as np
import pandas as pd

from src.drift_detection.scenarios import distances, generate_scenario, synthetic_taxi
from src.drift_detection.experiment import run
from src.streaming.replay import replay, NUMERIC, CATEGORICAL
from src.impact_simulator.validation_windows import evaluate
from src.fingerprint_memory.compare_windows import compare


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        self.pool = synthetic_taxi(6000, np.random.default_rng(0))

    def test_reproducibility_and_no_mutation(self):
        before = self.pool.copy(deep=True)
        a = generate_scenario(self.pool, "multi_feature_shift", 1000, 10)
        b = generate_scenario(self.pool, "multi_feature_shift", 1000, 10)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(self.pool, before)
        self.assertEqual(len(a), 1000)
        self.assertEqual(len(a.drop_duplicates()), 1000)
        # Each covariate-shift row, including its original label, came from the pool.
        self.assertEqual(len(a.merge(self.pool, how="inner")), len(a))

    def test_controlled_directions(self):
        normal = generate_scenario(self.pool, "normal", 1000)
        distance = generate_scenario(self.pool, "distance_shift", 1000)
        passenger = generate_scenario(self.pool, "passenger_shift", 1000)
        multi = generate_scenario(self.pool, "multi_feature_shift", 1000)
        self.assertGreater(distance.trip_distance.mean(), normal.trip_distance.mean())
        self.assertGreater(passenger.passenger_count.mean(), normal.passenger_count.mean())
        self.assertGreater(multi.trip_distance.mean(), normal.trip_distance.mean())
        self.assertGreater(multi.passenger_count.mean(), normal.passenger_count.mean())

    def test_concept_shift_preserves_inputs(self):
        normal = generate_scenario(self.pool, "normal", 1000)
        shifted = generate_scenario(self.pool, "concept_shift", 1000)
        pd.testing.assert_frame_equal(normal.drop(columns="fare_amount"), shifted.drop(columns="fare_amount"))
        np.testing.assert_allclose(shifted.fare_amount - normal.fare_amount, 8)
        self.assertTrue(all(v == 0 for v in distances(normal, shifted).values()))

    def test_invalid_scenarios(self):
        for scenario, n in [("unknown", 5), ("normal", 0), ("normal", True), ("normal", 6001)]:
            with self.assertRaises(ValueError):
                generate_scenario(self.pool, scenario, n)

    def test_experiment_reproducibility_and_concept_blind_spot(self):
        detail, summary, meta = run(seed=42, n=150, calibration_runs=20, trials=2)
        other, other_summary, other_meta = run(seed=42, n=150, calibration_runs=20, trials=2)
        pd.testing.assert_frame_equal(detail, other)
        pd.testing.assert_frame_equal(summary, other_summary)
        self.assertEqual(meta, other_meta)
        normal = detail[detail.scenario.eq("normal")].reset_index(drop=True)
        concept = detail[detail.scenario.eq("concept_shift")].reset_index(drop=True)
        self.assertEqual(normal.input_alert.tolist(), concept.input_alert.tolist())
        self.assertTrue((concept.mae > normal.mae + 5).all())


def frame(times, values):
    return pd.DataFrame({"tpep_pickup_datetime": times, **{c: values for c in NUMERIC + CATEGORICAL}})


class WindowRegressionTests(unittest.TestCase):
    def test_ties_and_tail_keep_all_rows(self):
        ref = frame(["2025-01-01"], [1])
        current = frame(["2025-01-02", "2025-01-03", "2025-01-03",
                         "2025-01-04", "2025-01-05", "2025-01-06"], [1, 2, 3, 4, 5, 6])
        before = current.copy(deep=True)
        result = replay(ref, current, window_size=2)
        self.assertEqual(result.n.tolist(), [3, 3])
        self.assertEqual(result.n.sum(), len(current))
        self.assertLess(result.end.iloc[0], result.start.iloc[1])
        self.assertTrue(result.eligible.all())
        pd.testing.assert_frame_equal(current, before)

    def test_small_only_window_is_not_eligible(self):
        ref = frame(["2025-01-01"], [1])
        current = frame(["2025-01-02"], [2])
        result = replay(ref, current, 5)
        self.assertEqual(result.n.tolist(), [1])
        self.assertFalse(result.eligible.iloc[0])
        self.assertTrue(compare(result, min_n=1).empty)

    def test_error_metrics_use_actual_window_lengths(self):
        from unittest.mock import Mock
        ref = frame(["2025-01-01"], [1])
        current = frame(["2025-01-02", "2025-01-03", "2025-01-03",
                         "2025-01-04", "2025-01-05", "2025-01-06"], [1, 2, 3, 4, 5, 6])
        current["fare_amount"] = 0
        model = Mock()
        model.predict.side_effect = lambda x: x.trip_distance.to_numpy()
        result = evaluate(ref, current, model, 2)
        self.assertEqual(result.n.tolist(), [3, 3])
        np.testing.assert_allclose(result.mae, [2, 5])
        np.testing.assert_allclose(result.rmse, np.sqrt([14/3, 77/3]))

    def test_invalid_minimum(self):
        ref = frame(["2025-01-01"], [1])
        cur = frame(["2025-01-02"], [1])
        for minimum in [0, True, 3]:
            with self.assertRaises(ValueError):
                replay(ref, cur, 2, minimum)


class ReviewRegressionTests(unittest.TestCase):
    def test_full_pool_and_constant_feature_rejected(self):
        pool = synthetic_taxi(100, np.random.default_rng(42))
        with self.assertRaisesRegex(ValueError, "smaller"):
            generate_scenario(pool, "distance_shift", len(pool))
        with self.assertRaisesRegex(ValueError, "variation"):
            generate_scenario(pool.assign(trip_distance=2.), "distance_shift", 20)
        # Normal and label-only scenarios may legitimately use the full pool.
        self.assertEqual(len(generate_scenario(pool, "normal", len(pool))), len(pool))
        self.assertEqual(len(generate_scenario(pool, "concept_shift", len(pool))), len(pool))

    def test_reversed_or_unchanged_draw_rejected(self):
        from unittest.mock import patch
        pool = synthetic_taxi(10, np.random.default_rng(42))
        pool["trip_distance"] = [1.] * 5 + [6.] * 5
        with patch("src.drift_detection.scenarios.np.random.default_rng") as rng:
            rng.return_value.choice.return_value = np.array([0, 1, 2])
            with self.assertRaisesRegex(ValueError, "did not increase"):
                generate_scenario(pool, "distance_shift", 3)

    def test_categorical_shift(self):
        pool = synthetic_taxi(6000, np.random.default_rng(42))
        a = generate_scenario(pool, "location_shift", 1000, weight=4.)
        self.assertGreater(a.PULocationID.le(5).mean(), pool.PULocationID.le(5).mean())
        self.assertEqual(len(a.merge(pool, how="inner")), len(a))

    def test_experiment_input_types(self):
        for args in [(True, 20, 20, 1), (-1, 20, 20, 1), (42, 20.5, 20, 1),
                     (42, 20, True, 1), (42, 20, 20, True), (42, 20, 20, 1.5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                run(*args)

    def test_new_fingerprints_reject_shared_timestamp_but_legacy_accepts(self):
        reference = frame(["2025-01-01"], [1])
        current = frame(["2025-01-02", "2025-01-03"], [2, 3])
        result = replay(reference, current, 1)
        result.loc[1, "start"] = result.loc[0, "end"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            compare(result, min_n=1)
        self.assertEqual(len(compare(result.drop(columns="eligible"), min_n=1)), 2)

    def test_joint_calibration_and_study(self):
        from src.drift_detection.robustness import study, wilson
        detail, summary, meta = study(seeds=(42,), weights=(8.,), n=150, calibration_runs=20, trials=2)
        self.assertEqual(len(detail), 12)
        self.assertEqual(len(summary), 6)
        settings = meta["runs"][0]
        self.assertEqual(settings["joint_calibration_runs"], 20)
        for name, scale in settings["scale"].items():
            self.assertAlmostEqual(settings["thresholds"][name], scale * settings["joint_cutoff"])
        flags = detail[list(settings["thresholds"])].gt(pd.Series(settings["thresholds"]))
        self.assertEqual(flags.any(axis=1).tolist(), detail.input_alert.tolist())
        normal = detail[detail.scenario.eq("normal")]
        concept = detail[detail.scenario.eq("concept_shift")]
        self.assertEqual(normal.input_alert.tolist(), concept.input_alert.tolist())
        lo, hi = wilson(0, 20)
        self.assertAlmostEqual(lo, 0.)
        self.assertGreater(hi, 0.)
        self.assertTrue((summary.wilson_low <= summary.input_alert_rate + 1e-12).all())
        self.assertTrue((summary.wilson_high >= summary.input_alert_rate - 1e-12).all())
