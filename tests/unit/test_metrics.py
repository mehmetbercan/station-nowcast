import math
import unittest

import numpy as np

from station_nowcast.metrics import calc_metrics, make_class_bins, to_class_indices


class TestPrecipitationMetrics(unittest.TestCase):
    def test_interval_boundaries_and_missing_observations(self):
        edges, means = make_class_bins([(0, 2), (2, 6)])
        self.assertEqual(means, [1, 4])
        labels, valid = to_class_indices([-1, 0, 1.99, 2, 5.99, 6, np.nan], edges)
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])
        np.testing.assert_array_equal(valid, [False, True, True, True, True, False, False])

    def test_invalid_intervals_are_rejected(self):
        for intervals in ([], [(2, 2)], [(0, 2), (3, 5)], [(0, 3), (2, 5)]):
            with self.subTest(intervals=intervals), self.assertRaises(ValueError):
                make_class_bins(intervals)

    def test_confusion_matrix_accuracy_and_midpoint_error(self):
        # Two exact forecasts and two errors of three and six precipitation units.
        metrics = calc_metrics([0, 0, 1, 2], [0, 1, 1, 0], [1, 4, 7])
        np.testing.assert_array_equal(metrics["ConfusionMatrix"], [[1, 1, 0], [0, 1, 0], [1, 0, 0]])
        self.assertEqual(metrics["ACC"], 0.5)
        self.assertAlmostEqual(metrics["RMSE"], math.sqrt(45 / 4))

    def test_constant_observations_have_undefined_relative_error(self):
        metrics = calc_metrics([0, 0], [0, 0], [1, 4])
        self.assertEqual(metrics["RMSE"], 0)
        self.assertTrue(math.isnan(metrics["RSE"]))
