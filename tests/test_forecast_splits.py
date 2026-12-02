import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd

from station_nowcast.config import TrainConfig
from station_nowcast.workflow import ForecastSamples


class ForecastSplitTests(unittest.TestCase):
    def setUp(self):
        self.config = TrainConfig(
            "", "", ["a"], "a", "rain", ["sensor"], 2,
            [(0, 20), (20, 50)], time_step_minutes=15,
        )
        self.index = pd.date_range("2024-04-01", periods=40, freq="15min", tz="UTC")
        self.frame = pd.DataFrame(
            {"sensor_a": np.arange(40.0), "rain_a": np.arange(40.0),
             "event_id_a": np.repeat([1, 2], 20)}, index=self.index,
        )

    def samples(self):
        reader = Mock()
        reader.load_station_inputs.return_value = self.frame
        return ForecastSamples.from_events(self.config, reader)

    def test_exact_horizon_missing_data_and_storm_boundaries(self):
        self.frame = self.frame.drop(self.index[6])
        self.frame.loc[self.index[8], "sensor_a"] = np.nan
        self.frame.loc[self.index[11], "rain_a"] = np.nan
        s = self.samples()
        by_input = dict(zip(s.X[:, 0].tolist(), s.target.tolist()))
        expected = {i: i + 2 for i in range(38)
                    if i not in (4, 6, 8, 9, 18, 19)}
        self.assertEqual(by_input, expected)
        # The predictor at a future time is irrelevant to the current sample.
        self.frame.loc[self.index[8], "sensor_a"] = 8.0
        self.frame.loc[self.index[10], "sensor_a"] = np.nan
        self.assertEqual(dict(zip(self.samples().X[:, 0], self.samples().target))[8], 10)

    def test_shuffled_splits_are_disjoint_in_both_timestamp_roles(self):
        # One storm is sufficient for all three splits.
        self.frame["event_id_a"] = 1
        samples = self.samples()
        splits = samples.split(42)
        previous = set()
        retained = set()
        owners = {}
        for name, s in splits.items():
            self.assertGreater(len(s.target), 0)
            np.testing.assert_array_equal(s.input_time, samples.split(42)[name].input_time)
            end = s.input_time + np.timedelta64(30, "m")
            endpoints = set(s.input_time) | set(end)
            self.assertTrue(previous.isdisjoint(endpoints))
            previous.update(endpoints)
            retained.update(s.input_time)
            owners.update(dict.fromkeys(endpoints, name))
        for t in set(samples.input_time) - retained:
            self.assertNotEqual(owners[t], owners[t + np.timedelta64(30, "m")])
        self.assertFalse(np.array_equal(splits["train"].input_time,
                                        samples.split(9)["train"].input_time))

    def test_config_must_match_recorded_event_cadence(self):
        self.frame.attrs["time_step_minutes"] = 30
        with self.assertRaisesRegex(ValueError, "event file cadence"):
            self.samples()

    def test_saved_archive_round_trip_and_config_validation(self):
        self.config.time_step_minutes = None  # Regular-grid legacy input.
        s = self.samples().split(42)["test"]
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "test.npz"
            s.save(p)
            loaded = ForecastSamples.load(p, self.config)
            for name in ("X", "input_time", "target"):
                np.testing.assert_array_equal(getattr(s, name), getattr(loaded, name))
            np.testing.assert_array_equal(s.labels(), loaded.labels())
            self.config.forecast_horizon_in_time_steps = 1
            with self.assertRaisesRegex(ValueError, "lead time"):
                ForecastSamples.load(p, self.config)

    def test_archive_preserves_subsecond_timestamps_across_timezones(self):
        local = self.index.tz_convert("Europe/Istanbul") + pd.Timedelta(nanoseconds=123)
        self.frame.index = local
        samples = self.samples()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "timestamps.npz"
            samples.save(path)
            loaded = ForecastSamples.load(path, self.config)
        first_utc = local[0].tz_convert("UTC").tz_localize(None).to_datetime64()
        self.assertEqual(loaded.input_time[0], first_utc)
        np.testing.assert_array_equal(loaded.input_time, samples.input_time)

    def test_archive_rejects_missing_predictor_row(self):
        samples = self.samples()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "incomplete.npz"
            samples.save(path)
            with np.load(path, allow_pickle=False) as saved:
                contents = dict(saved)
            contents["X"] = contents["X"][:-1]
            np.savez_compressed(path, **contents)
            with self.assertRaisesRegex(ValueError, "inconsistent array dimensions"):
                ForecastSamples.load(path, self.config)


if __name__ == "__main__":
    unittest.main()
