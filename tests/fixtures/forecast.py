"""Small station records shared by forecast preparation and archive tests."""

from unittest.mock import Mock

import numpy as np
import pandas as pd

from station_nowcast.config import TrainConfig
from station_nowcast.data.reader import StationDataReader
from station_nowcast.workflow import ForecastSamples


def forecast_config():
    return TrainConfig(
        inputs_dir="", model_dir="", stations=["A"], target_station="A",
        target_column="rain", feature_columns=["sensor"],
        forecast_horizon_in_time_steps=2, time_step_minutes=15,
        class_intervals=[(0, 20), (20, 50)],
    )


def station_observations():
    times = pd.date_range("2024-04-01", periods=40, freq="15min", tz="UTC")
    # Observation values identify the original row even after shuffling.
    return pd.DataFrame(
        {
            "sensor_A": np.arange(40, dtype=float),
            "rain_A": np.arange(40, dtype=float),
            "event_id_A": np.repeat([1, 2], 20),
        },
        index=times,
    )


def prepare_samples(config, frame):
    reader = Mock(spec=StationDataReader)
    reader.load_station_inputs.return_value = frame
    return ForecastSamples.from_events(config, reader)
