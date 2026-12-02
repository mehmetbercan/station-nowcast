import unittest
from itertools import combinations

import numpy as np

from tests.fixtures.forecast import forecast_config, prepare_samples, station_observations


class TestForecastSamples(unittest.TestCase):
    def setUp(self):
        self.config = forecast_config()
        self.frame = station_observations()

    def test_targets_follow_the_configured_lead_within_the_same_storm(self):
        samples = prepare_samples(self.config, self.frame)
        starts = np.r_[0:18, 20:38]
        np.testing.assert_array_equal(samples.X[:, 0], starts)
        np.testing.assert_array_equal(samples.target, starts + 2)

    def test_missing_timestamps_and_observations_exclude_only_affected_pairs(self):
        times = self.frame.index
        frame = self.frame.drop(times[6])
        frame.loc[times[8], "sensor_A"] = np.nan
        frame.loc[times[11], "rain_A"] = np.nan
        samples = prepare_samples(self.config, frame)

        # Starts 4, 6, 8, and 9 lose a required observation.
        # Starts 18 and 19 would forecast across the storm boundary.
        starts = [i for i in range(38) if i not in (4, 6, 8, 9, 18, 19)]
        np.testing.assert_array_equal(samples.X[:, 0], starts)
        np.testing.assert_array_equal(samples.target, np.asarray(starts) + 2)

    def test_missing_future_predictor_does_not_discard_an_observed_target(self):
        frame = self.frame
        frame.loc[frame.index[10], "sensor_A"] = np.nan
        samples = prepare_samples(self.config, frame)
        matches = samples.X[:, 0] == 8
        np.testing.assert_array_equal(samples.target[matches], [10])

    def test_configured_cadence_must_match_recorded_cadence(self):
        self.frame.attrs["time_step_minutes"] = 30
        with self.assertRaisesRegex(ValueError, "event file cadence"):
            prepare_samples(self.config, self.frame)

    def test_legacy_records_infer_cadence_from_the_event_grid(self):
        self.config.time_step_minutes = None
        samples = prepare_samples(self.config, self.frame)
        self.assertEqual(samples.schema["time_step_minutes"], 15)
        np.testing.assert_array_equal(samples.target, samples.X[:, 0] + 2)


class TestForecastSplits(unittest.TestCase):
    def setUp(self):
        frame = station_observations()
        frame["event_id_A"] = 1
        self.samples = prepare_samples(forecast_config(), frame)
        self.lead = np.timedelta64(30, "m")

    def test_input_and_target_timestamps_are_disjoint_across_splits(self):
        splits = self.samples.split(seed=42)
        self.assertEqual(set(splits), {"train", "validation", "test"})
        endpoints = {}
        for name, sample in splits.items():
            self.assertGreater(len(sample.target), 0, name)
            endpoints[name] = set(sample.input_time) | set(sample.input_time + self.lead)
        for left, right in combinations(endpoints, 2):
            with self.subTest(left=left, right=right):
                self.assertFalse(endpoints[left] & endpoints[right])

    def test_every_omitted_pair_connects_two_different_splits(self):
        owners = {}
        retained = set()
        for name, sample in self.samples.split(seed=42).items():
            owners.update(dict.fromkeys(sample.input_time, name))
            owners.update(dict.fromkeys(sample.input_time + self.lead, name))
            retained.update(sample.input_time)
        for start in set(self.samples.input_time) - retained:
            self.assertNotEqual(owners[start], owners[start + self.lead])

    def test_random_seed_reproduces_the_shuffle(self):
        first = self.samples.split(seed=42)
        repeated = self.samples.split(seed=42)
        for name, sample in first.items():
            np.testing.assert_array_equal(sample.input_time, repeated[name].input_time)
        train_times = first["train"].input_time
        self.assertFalse(np.array_equal(train_times, np.sort(train_times)))
        self.assertFalse(np.array_equal(train_times, self.samples.split(seed=9)["train"].input_time))
