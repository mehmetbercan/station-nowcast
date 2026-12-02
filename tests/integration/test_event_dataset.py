import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from station_nowcast.config import CreateEventsConfig
from station_nowcast.data.event_dataset import EventDatasetCreator


class TestEventDatasetCreator(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.config = CreateEventsConfig(
            input_path=str(directory / "stations.csv"), output_dir=str(directory / "events"),
            stations=["A", "B"], timestamp_column="time", station_column="station",
            precipitation_column="rain", feature_columns=["sun"], time_step_minutes=60,
            mit_cold_hours=1, mit_warm_hours=2, global_event_buffer_hours=1,
            event_total_threshold_1h=0, event_total_threshold_longer=0,
        )

    def create(self, rows):
        data = pd.DataFrame(rows, columns=["time", "station", "rain", "sun"])
        data.to_csv(self.config.input_path, index=False)
        directory = Path(EventDatasetCreator(self.config).run())
        return {s: joblib.load(directory / f"{s}_training_data.joblib") for s in self.config.stations}

    def test_shared_windows_align_stations_and_reset_accumulation(self):
        times = pd.date_range("2024-04-01", periods=12, freq="h")
        frames = self.create([
            (times[0], "A", 2, 8), (times[1], "B", 3, 9),
            (times[5], "A", 4, 7), (times[5], "B", 5, 6),
            (times[11], "A", 8, 3),  # Only A observed the last storm.
        ])
        for frame in frames.values():
            self.assertEqual(frame.index.tolist(), times[[0, 1, 5]].tolist())
            self.assertEqual(frame["cum_hour"].tolist(), [0, 1, 0])
            self.assertEqual(frame.attrs["time_step_minutes"], 60)
        self.assertEqual(frames["A"]["cum_pcp"].tolist(), [2, 2, 4])
        self.assertEqual(frames["B"]["cum_pcp"].tolist(), [0, 3, 5])
        self.assertTrue(pd.isna(frames["A"].loc[times[1], "sun"]))
        self.assertEqual(frames["A"]["event_id"].tolist(), frames["B"]["event_id"].tolist())

    def test_same_wet_hour_spacing_uses_the_seasonal_interevent_time(self):
        self.config.global_event_buffer_hours = 0
        rows = []
        for date in ("2024-03-01", "2024-04-01"):
            for hour in (0, 2):
                for station in self.config.stations:
                    rows.append((pd.Timestamp(date) + pd.Timedelta(hours=hour), station, 2, 1))
        frame = self.create(rows)["A"]
        self.assertEqual(frame.loc["2024-03-01", "cum_pcp"].tolist(), [2, 2])
        self.assertEqual(frame.loc["2024-04-01", "cum_pcp"].tolist(), [2, 2, 4])
        self.assertEqual(frame.loc["2024-03-01", "event_id"].nunique(), 2)
        self.assertEqual(frame.loc["2024-04-01", "event_id"].nunique(), 1)

    def test_no_event_survives_when_one_station_is_below_threshold(self):
        self.config.event_total_threshold_1h = 2
        with self.assertRaisesRegex(ValueError, "No events shared"):
            self.create([("2024-04-01", "A", 3, 1), ("2024-04-01", "B", 1, 1)])

    def test_dry_stations_report_no_shared_event(self):
        with self.assertRaisesRegex(ValueError, "No events shared"):
            self.create([("2024-04-01", "A", 0, 1), ("2024-04-01", "B", 0, 1)])
