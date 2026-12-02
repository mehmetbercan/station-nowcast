"""Create event-based cumulative-precipitation datasets."""

import os
from dataclasses import asdict

import joblib
import numpy as np
import pandas as pd

from ..config import CreateEventsConfig
from .reader import StationDataReader


class EventDatasetCreator:
    """Find shared precipitation events and save per-station model inputs."""

    def __init__(self, config: CreateEventsConfig):
        self.config = config
        self.reader = StationDataReader()

    def run(self) -> str:
        cfg = self.config

        if cfg.time_step_minutes <= 0:
            raise ValueError("time_step_minutes must be positive.")
        if not cfg.stations:
            raise ValueError("At least one station is required.")

        stations = [str(station) for station in cfg.stations]
        station_frames = self.reader.read_precipitation_csv(
            path=cfg.input_path,
            timestamp_column=cfg.timestamp_column,
            station_column=cfg.station_column,
            precipitation_column=cfg.precipitation_column,
            feature_columns=cfg.feature_columns,
            stations=stations,
        )

        station_events = {
            station: self._find_station_events(frame)
            for station, frame in station_frames.items()
        }
        shared_events = self._find_shared_events(station_events, stations)

        if not shared_events:
            raise ValueError("No events shared by all configured stations were found.")

        os.makedirs(cfg.output_dir, exist_ok=True)
        output_dir = os.path.join(
            cfg.output_dir,
            f"events_{len(stations)}stations",
        )
        os.makedirs(output_dir, exist_ok=True)

        for station, frame in station_frames.items():
            event_frames = []

            for event_id, start, end in shared_events:
                index = pd.date_range(
                    start=start,
                    end=end,
                    freq=f"{cfg.time_step_minutes}min",
                )
                event_frame = frame.loc[start:end].reindex(index).copy()

                # Missing precipitation within an event window represents zero
                # accumulation; other predictors are left as provided.
                precipitation = cfg.precipitation_column
                event_frame[precipitation] = event_frame[precipitation].fillna(0)
                event_frame["cum_pcp"] = event_frame[precipitation].cumsum()
                event_frame["cum_hour"] = (
                    (event_frame.index - event_frame.index[0]).total_seconds()
                    / 3600
                )
                event_frame["event_id"] = event_id
                event_frames.append(event_frame)

            result = pd.concat(event_frames).sort_index()
            keep_columns = list(
                dict.fromkeys(
                    [
                        "cum_pcp",
                        "cum_hour",
                        cfg.precipitation_column,
                        *cfg.feature_columns,
                        "event_id",
                    ]
                )
            )
            result = result.loc[:, keep_columns]
            result.attrs["time_step_minutes"] = cfg.time_step_minutes

            joblib.dump(
                result,
                os.path.join(output_dir, f"{station}_training_data.joblib"),
            )

        return output_dir

    def _find_station_events(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Identify and filter events at one station."""
        cfg = self.config
        precipitation = frame[cfg.precipitation_column]

        event_ids = []
        event_id = 0
        last_wet_time = None

        for timestamp, value in precipitation.items():
            if pd.notna(value) and value > 0:
                mit_hours = (
                    cfg.mit_cold_hours
                    if timestamp.month in (10, 11, 12, 1, 2, 3)
                    else cfg.mit_warm_hours
                )
                if (
                    last_wet_time is None
                    or (timestamp - last_wet_time).total_seconds() / 3600
                    > mit_hours
                ):
                    event_id += 1

                last_wet_time = timestamp
                event_ids.append(event_id)
            else:
                event_ids.append(np.nan)

        working = frame.copy()
        working["event_id"] = event_ids

        summary = self._summarize_events(working)
        for candidate_id, event in summary.iterrows():
            threshold = cfg.event_total_threshold_1h
            if event["duration_hours"] > 1:
                threshold = cfg.event_total_threshold_longer

            if event["total_precip"] <= threshold:
                working.loc[
                    working["event_id"] == candidate_id,
                    ["event_id", cfg.precipitation_column],
                ] = np.nan

        return self._summarize_events(working)

    def _summarize_events(self, frame: pd.DataFrame) -> pd.DataFrame:
        precipitation = self.config.precipitation_column
        event_ids = frame["event_id"]
        event_times = frame.index.to_series().groupby(event_ids)
        summary = pd.DataFrame({
            "start": event_times.min(),
            "end": event_times.max(),
            "total_precip": frame[precipitation].groupby(event_ids).sum(),
        })

        timestep_hours = self.config.time_step_minutes / 60
        summary["duration_hours"] = (
            (summary["end"] - summary["start"]).dt.total_seconds() / 3600
            + timestep_hours
        )
        return summary

    def _find_shared_events(self, station_events, stations):
        """Merge nearby station events and retain groups represented at all stations."""
        records = []
        for station, events in station_events.items():
            for event in events.itertuples():
                records.append((event.start, event.end, station))

        if not records:
            return []

        records.sort(key=lambda record: record[0])
        buffer = pd.Timedelta(hours=self.config.global_event_buffer_hours)

        groups = []
        group_start, group_end, group_stations = (
            records[0][0],
            records[0][1],
            {records[0][2]},
        )

        for start, end, station in records[1:]:
            if start <= group_end + buffer:
                group_end = max(group_end, end)
                group_stations.add(station)
            else:
                groups.append((group_start, group_end, group_stations))
                group_start, group_end, group_stations = start, end, {station}

        groups.append((group_start, group_end, group_stations))

        required_stations = set(stations)
        return [
            (event_id, start, end)
            for event_id, (start, end, present) in enumerate(groups, start=1)
            if present == required_stations
        ]