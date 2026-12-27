import unittest
import numpy as np
import pandas as pd
from src.train_taxi import FEATURES, make_model

class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"trip_distance": [1.0, 2.0, 3.0], "passenger_count": [1, 2, 1], "PULocationID": [1, 2, 1], "DOLocationID": [2, 3, 2], "pickup_hour": [8, 9, 10], "pickup_weekday": [2, 2, 3]})
        self.model = make_model().fit(self.x, [8.0, 12.0, 15.0])

    def test_unseen_category_produces_finite_prediction(self):
        sample = self.x.iloc[:1].copy()
        sample["DOLocationID"] = 999
        pred = self.model.predict(sample)
        self.assertEqual(len(pred), 1)
        self.assertTrue(np.isfinite(pred).all())

    def test_extra_target_column_is_ignored(self):
        altered = self.x.copy()
        altered["fare_amount"] = [1000, 2000, 3000]
        np.testing.assert_allclose(self.model.predict(self.x), self.model.predict(altered))

    def test_required_feature_and_target_separation(self):
        self.assertNotIn("fare_amount", FEATURES)
        with self.assertRaises(ValueError):
            self.model.predict(self.x.drop(columns=["trip_distance"]))


from src.drift_detection.batch_compare import numeric_ks, categorical_tv

class DistributionTests(unittest.TestCase):
    def test_distances(self):
        self.assertAlmostEqual(numeric_ks([1, 2], [1, 2]), 0.0)
        self.assertAlmostEqual(numeric_ks([1, 2], [3, 4]), 1.0)
        self.assertAlmostEqual(categorical_tv(["a", "b"], ["b", "a"]), 0.0)
        self.assertAlmostEqual(categorical_tv(["a", "a", "b", "b"], ["b", "b", "c", "c"]), 0.5)
        self.assertAlmostEqual(categorical_tv(["a"], ["b"]), 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            numeric_ks([], [1])
        with self.assertRaises(ValueError):
            numeric_ks([float("nan")], [1])
        with self.assertRaises(ValueError):
            categorical_tv([None], ["a"])
        with self.assertRaises(ValueError):
            categorical_tv([], ["a"])
            
