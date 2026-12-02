import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from station_nowcast.workflow import ForecastSamples
from tests.fixtures.forecast import forecast_config, prepare_samples, station_observations


class TestSplitArchive(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.npz"
        self.config = forecast_config()
        self.frame = station_observations()

    def test_round_trip_preserves_features_targets_timestamps_and_labels(self):
        self.config.time_step_minutes = None
        original = prepare_samples(self.config, self.frame).split(seed=42)["test"]
        original.save(self.path)
        restored = ForecastSamples.load(self.path, self.config)

        np.testing.assert_array_equal(restored.X, original.X)
        np.testing.assert_array_equal(restored.target, original.target)
        np.testing.assert_array_equal(restored.input_time, original.input_time)
        np.testing.assert_array_equal(restored.labels(), original.labels())
        self.assertEqual(restored.schema, original.schema)

    def test_loading_rejects_a_different_forecast_horizon(self):
        prepare_samples(self.config, self.frame).save(self.path)
        self.config.forecast_horizon_in_time_steps = 1
        with self.assertRaisesRegex(ValueError, "lead time"):
            ForecastSamples.load(self.path, self.config)

    def test_round_trip_preserves_utc_instants_and_nanosecond_precision(self):
        local = self.frame.index.tz_convert("Europe/Istanbul") + pd.Timedelta(nanoseconds=123)
        self.frame.index = local
        original = prepare_samples(self.config, self.frame)
        original.save(self.path)
        restored = ForecastSamples.load(self.path, self.config)
        first_utc = local[0].tz_convert("UTC").tz_localize(None).to_datetime64()

        self.assertEqual(restored.input_time[0], first_utc)
        np.testing.assert_array_equal(restored.input_time, original.input_time)

    def test_loading_rejects_an_archive_with_a_missing_feature_row(self):
        prepare_samples(self.config, self.frame).save(self.path)
        with np.load(self.path, allow_pickle=False) as archive:
            arrays = dict(archive)
        arrays["X"] = arrays["X"][:-1]
        np.savez_compressed(self.path, **arrays)

        with self.assertRaisesRegex(ValueError, "inconsistent array dimensions"):
            ForecastSamples.load(self.path, self.config)
