import unittest
import pandas as pd
from src.streaming.replay import replay, NUMERIC, CATEGORICAL

def frame(times, values):
    data = {"tpep_pickup_datetime": times}
    for col in NUMERIC + CATEGORICAL:
        data[col] = values
    return pd.DataFrame(data)

class ReplayTests(unittest.TestCase):
    def test_order_windows_and_metrics(self):
        ref = frame(["2025-01-01", "2025-01-01"], [1, 1])
        cur = frame(["2025-01-04", "2025-01-02", "2025-01-03"], [2, 1, 1])
        before = cur.copy(deep=True)
        out = replay(ref, cur, 2, min_window_size=1)
        self.assertEqual(out["n"].tolist(), [2, 1])
        self.assertEqual(out["ks_trip_distance"].tolist(), [0.0, 1.0])
        self.assertEqual(out["tv_PULocationID"].tolist(), [0.0, 1.0])
        self.assertEqual(out["start"].tolist(), [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-04")])
        pd.testing.assert_frame_equal(cur, before)

    def test_invalid_inputs(self):
        ref = frame(["2025-01-01"], [1])
        cur = frame(["2025-01-02"], [1])
        self.assertRaises(ValueError, replay, ref, cur, 0)
        self.assertRaises(ValueError, replay, ref, cur, True)
        self.assertRaises(ValueError, replay, cur, ref, 1)
        self.assertRaises(ValueError, replay, ref.iloc[:0], cur, 1)
        self.assertRaises(ValueError, replay, ref, ref, 1)
        cur.loc[0, "tpep_pickup_datetime"] = None
        self.assertRaises(ValueError, replay, ref, cur, 1)
    def test_validation_window_errors(self):
        from unittest.mock import Mock
        from src.impact_simulator.validation_windows import evaluate
        ref = frame(["2025-01-01"], [1])
        cur = frame(["2025-01-04", "2025-01-02", "2025-01-03"], [4, 2, 3])
        cur["fare_amount"] = [1, 1, 1]
        before = cur.copy(deep=True)
        model = Mock()
        model.predict.side_effect = lambda x: x["trip_distance"].to_numpy()
        out = evaluate(ref, cur, model, 2, min_window_size=1)
        self.assertEqual(out["n"].tolist(), [2, 1])
        self.assertEqual(out["mae"].tolist(), [1.5, 3.0])
        self.assertAlmostEqual(out["rmse"].iloc[0], 2.5 ** 0.5)
        self.assertEqual(out["rmse"].iloc[1], 3.0)
        self.assertNotIn("fare_amount", model.predict.call_args.args[0].columns)
        pd.testing.assert_frame_equal(cur, before)
        model.predict.side_effect = None
        model.predict.return_value = [1, 2]
        self.assertRaises(ValueError, evaluate, ref, cur, model, 2)
        model.predict.return_value = [float("nan")] * 3
        self.assertRaises(ValueError, evaluate, ref, cur, model, 2)
        model.predict.return_value = [1] * 3
        cur.loc[0, "fare_amount"] = float("nan")
        self.assertRaises(ValueError, evaluate, ref, cur, model, 2)
    def test_nearest_prior(self):
        from src.fingerprint_memory.compare_windows import compare, METRICS
        ref = frame(["2025-01-01"], [1])
        cur = frame(["2025-01-02", "2025-01-03", "2025-01-04"], [1, 1, 2])
        windows = replay(ref, cur, 1)
        before = windows.copy(deep=True)
        out = compare(windows, min_n=1)
        self.assertTrue(pd.isna(out.loc[0, "nearest_prior"]))
        self.assertEqual(out["nearest_prior"].iloc[1:].tolist(), [1, 1])
        self.assertEqual(out["distance"].iloc[1:].tolist(), [0.0, 1.0])
        self.assertTrue(compare(windows, min_n=2).empty)
        pd.testing.assert_frame_equal(windows, before)
        self.assertRaises(ValueError, compare, windows.iloc[::-1], 1)
        self.assertRaises(ValueError, compare, windows, 0)
        windows.loc[0, METRICS[0]] = float("nan")
        self.assertRaises(ValueError, compare, windows, 1)
        