import unittest
from itertools import combinations

import numpy as np

from station_nowcast.config import SplitPercentages
from station_nowcast.workflow import ForecastSamples


def forecast_pairs(hours):
    hours = np.array(hours)
    return ForecastSamples(
        X=hours[:, None], target=hours,
        input_time=np.datetime64("2024-01-01T00") + hours * np.timedelta64(1, "h"),
        schema={"time_step_minutes": 60, "forecast_horizon_in_time_steps": 1},
    )


class SplitPercentagesTests(unittest.TestCase):
    def test_shares_when_all_pairs_are_disjoint(self):
        samples = forecast_pairs(range(0, 200, 2))
        for percentages, expected in [
            (SplitPercentages(), {"train": 80, "validation": 10, "test": 10}),
            (SplitPercentages(60, 20, 20), {"train": 60, "validation": 20, "test": 20}),
            (SplitPercentages(90, 10, 0), {"train": 90, "validation": 10}),
            (SplitPercentages(90, 0, 10), {"train": 90, "test": 10}),
            (SplitPercentages(100, 0, 0), {"train": 100}),
        ]:
            with self.subTest(percentages=percentages):
                splits = samples.split(42, percentages)
                self.assertEqual({k: len(v.target) for k, v in splits.items()}, expected)

    def test_adjacent_pairs_keep_both_endpoints_in_one_split(self):
        samples = forecast_pairs(range(48))
        for percentages in (SplitPercentages(), SplitPercentages(90, 10, 0)):
            splits = samples.split(42, percentages)
            endpoints = []
            for split in splits.values():
                starts = split.input_time
                endpoints.append(set(starts) | set(starts + np.timedelta64(1, "h")))
            for a, b in combinations(endpoints, 2):
                self.assertTrue(a.isdisjoint(b))

    def test_tiny_data_with_and_without_enough_disjoint_pairs(self):
        shares = SplitPercentages(50, 50, 0)
        with self.assertRaisesRegex(ValueError, "Too few"):
            forecast_pairs([0, 1]).split(1, shares)
        for seed in range(8):
            splits = forecast_pairs([0, 1, 2]).split(seed, shares)
            self.assertEqual([len(part.target) for part in splits.values()], [1, 1])

    def test_yaml_defaults_and_invalid_percentages(self):
        self.assertEqual(SplitPercentages.from_training_yaml({}), SplitPercentages())
        for value in (
            None, [90, 10, 0], {"train": 90, "test": 10},
            {"train": 0, "validation": 50, "test": 50},
            {"train": 90, "validation": 20, "test": -10},
            {"train": 80, "validation": 10, "test": 5},
            {"train": 90, "validation": True, "test": 9},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SplitPercentages.from_training_yaml({"split_percentages": value})
