import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from station_nowcast.data.reader import StationDataReader


class TestStationDataReader(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.reader = StationDataReader()

    def read_csv(self, rows, stations):
        path = self.directory / "observations.csv"
        path.write_text("when,station,rain,sun\n" + rows, encoding="utf-8")
        return self.reader.read_precipitation_csv(
            path, "when", "station", "rain", ["rain", "sun"], stations,
        )

    def test_csv_selects_and_sorts_each_station(self):
        frames = self.read_csv(
            "2024-01-02,21,2,8\n2024-01-01,14,4,6\n2024-01-01,21,1,3\n",
            [21],
        )
        self.assertEqual(list(frames), ["21"])
        self.assertEqual(list(frames["21"].columns), ["rain", "sun"])
        self.assertEqual(frames["21"].index.tolist(), list(pd.date_range("2024-01-01", periods=2)))
        self.assertEqual(frames["21"]["rain"].tolist(), [1, 2])

    def test_duplicate_timestamp_at_one_station_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate timestamps.*21"):
            self.read_csv("2024-01-01,21,1,3\n2024-01-01,21,2,4\n", [21])

    def test_missing_station_is_identified(self):
        with self.assertRaisesRegex(ValueError, "station 99"):
            self.read_csv("2024-01-01,21,1,3\n", [99])

    def write_station(self, name, index, rain, cadence):
        frame = pd.DataFrame({"rain": rain, "event_id": 1}, index=index)
        frame.attrs["time_step_minutes"] = cadence
        joblib.dump(frame, self.directory / f"{name}_training_data.joblib")

    def test_full_timeline_preserves_target_when_another_station_is_missing(self):
        times = pd.date_range("2024-01-01", periods=3, freq="15min")
        self.write_station("A", times, [1, 2, 3], 15)
        self.write_station("B", times[[0, 2]], [10, 30], 15)
        args = (["A", "B"], self.directory, "rain", ["rain"])
        complete = self.reader.load_station_inputs(*args)
        full = self.reader.load_station_inputs(*args, keep_missing=True)
        self.assertEqual(list(complete.index), list(times[[0, 2]]))
        self.assertEqual(list(full.index), list(times))
        self.assertEqual(full.loc[times[1], "rain_A"], 2)
        self.assertTrue(pd.isna(full.loc[times[1], "rain_B"]))
        self.assertEqual(full.attrs["time_step_minutes"], 15)

    def test_mismatched_station_cadences_are_rejected(self):
        time = pd.to_datetime(["2024-01-01"])
        self.write_station("A", time, [1], 15)
        self.write_station("B", time, [1], 30)
        with self.assertRaisesRegex(ValueError, "different time steps"):
            self.reader.load_station_inputs(["A", "B"], self.directory, "rain", [])
