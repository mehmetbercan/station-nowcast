"""Readers for standard-format precipitation data and event datasets."""

from pathlib import Path
from typing import Iterable, List

import joblib
import pandas as pd


class StationDataReader:
    """Read long-format input data and per-station event datasets.

    Expected input CSV columns include:
      - one timestamp column
      - one station-ID column
      - one precipitation column
      - configured predictor columns
    """

    def read_precipitation_csv(
        self,
        path: str,
        timestamp_column: str,
        station_column: str,
        precipitation_column: str,
        feature_columns: Iterable[str],
        stations: Iterable[str],
    ) -> dict:
        required = {
            timestamp_column,
            station_column,
            precipitation_column,
            *feature_columns,
        }
        frame = pd.read_csv(path)

        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

        frame[timestamp_column] = pd.to_datetime(frame[timestamp_column])
        frame[station_column] = frame[station_column].astype(str)

        requested = [str(station) for station in stations]
        selected = frame.loc[frame[station_column].isin(requested)]

        result = {}
        columns = list(dict.fromkeys([precipitation_column, *feature_columns]))

        for station in requested:
            station_frame = selected.loc[
                selected[station_column] == station, [timestamp_column, *columns]
            ].copy()
            station_frame = station_frame.set_index(timestamp_column).sort_index()

            if station_frame.index.has_duplicates:
                raise ValueError(
                    f"Input has duplicate timestamps for station {station}."
                )
            if station_frame.empty:
                raise ValueError(f"No input data found for station {station}.")

            result[station] = station_frame

        return result

    def load_station_inputs(
        self,
        stations: Iterable[str],
        directory: str,
        target_column: str,
        feature_columns: Iterable[str],
        *,
        keep_missing: bool = False,
    ) -> pd.DataFrame:
        """Keep the full event timeline on request for exact-time target lookup."""
        columns = list(dict.fromkeys([target_column, *feature_columns]))
        frames = []
        cadences = set()

        for station in stations:
            path = Path(directory) / f"{station}_training_data.joblib"
            if not path.is_file():
                raise FileNotFoundError(f"Event dataset not found: {path}")

            frame = joblib.load(path).sort_index()
            if "time_step_minutes" in frame.attrs:
                cadences.add(frame.attrs["time_step_minutes"])
            required = {*columns, "event_id"}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{path} is missing columns: {sorted(missing)}")

            selected = frame.loc[:, [*columns, "event_id"]]
            selected = selected.rename(
                columns=lambda column: f"{column}_{station}"
            )
            frames.append(selected)

        if not frames:
            raise ValueError("At least one station is required.")

        combined = frames[0]
        for frame in frames[1:]:
            combined = combined.join(frame, how="outer" if keep_missing else "inner")

        if len(cadences) > 1:
            raise ValueError("Station event files specify different time steps.")
        if cadences:
            combined.attrs["time_step_minutes"] = cadences.pop()
        return (combined if keep_missing else combined.dropna()).round(6)