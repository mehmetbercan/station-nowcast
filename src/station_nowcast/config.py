"""Configuration dataclasses and YAML loading."""

from dataclasses import dataclass
from math import isclose
from typing import List, Optional, Tuple

import yaml, os


@dataclass
class CreateEventsConfig:
    input_path: str
    output_dir: str
    stations: List[str]
    timestamp_column: str
    station_column: str
    precipitation_column: str
    feature_columns: List[str]
    time_step_minutes: int
    mit_cold_hours: float
    mit_warm_hours: float
    global_event_buffer_hours: float
    event_total_threshold_1h: float
    event_total_threshold_longer: float


@dataclass(frozen=True)
class SplitPercentages:
    train: float = 80
    validation: float = 10
    test: float = 10

    def __post_init__(self):
        values = (self.train, self.validation, self.test)
        if any(type(value) not in (int, float) or not 0 <= value <= 100 for value in values):
            raise ValueError("Split percentages must be numbers between 0 and 100.")
        if self.train == 0 or not isclose(sum(values), 100, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Split percentages must sum to 100 with a positive training share.")

    @classmethod
    def from_training_yaml(cls, training):
        if "split_percentages" not in training:
            return cls()
        values = training["split_percentages"]
        if not isinstance(values, dict) or set(values) != {"train", "validation", "test"}:
            raise ValueError("training.split_percentages requires train, validation and test.")
        return cls(**values)


@dataclass
class TrainConfig:
    inputs_dir: str
    model_dir: str
    stations: List[str]
    target_station: str
    target_column: str
    feature_columns: List[str]
    forecast_horizon_in_time_steps: int
    class_intervals: List[Tuple[float, float]]
    batch_size: int = 32
    epochs: int = 100
    patience: int = 10
    hidden_units: int = 64
    learning_rate: float = 0.001
    verbose: int = 1
    random_seed: int = 42
    time_step_minutes: Optional[int] = None
    split_percentages: SplitPercentages = SplitPercentages()


@dataclass
class TestConfig:
    inputs_dir: Optional[str]
    model_path: str
    stations: List[str]
    target_station: str
    target_column: str
    feature_columns: List[str]
    forecast_horizon_in_time_steps: int
    class_intervals: List[Tuple[float, float]]
    time_step_minutes: Optional[int] = None
    split_file: Optional[str] = None


def load_yaml(path: str, config_class):
    """Load a YAML file into a configuration dataclass."""
    with open(path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    if config_class is CreateEventsConfig:
        data = raw["data"]
        events = raw["events"]
        output = raw["output"]

        values = {
            "input_path": data["input_path"],
            "stations": [str(station) for station in data["stations"]],
            "timestamp_column": data["timestamp_column"],
            "station_column": data["station_column"],
            "precipitation_column": data["precipitation_column"],
            "feature_columns": data.get("feature_columns", []),
            "output_dir": output["directory"],
            **events,
        }
        return config_class(**values)

    if config_class is TrainConfig:
        data = raw["data"]
        nowcast = raw["nowcast"]
        model = raw["model"]
        training = raw["training"]
        output = raw["output"]

        if model.get("type", "mlp").lower() != "mlp":
            raise ValueError("This training workflow currently supports only 'mlp'.")

        return config_class(
            inputs_dir=data["inputs_dir"],
            stations=[str(station) for station in data["stations"]],
            target_station=str(nowcast["target_station"]),
            target_column=nowcast["target_column"],
            forecast_horizon_in_time_steps=nowcast[
                "forecast_horizon_in_time_steps"
            ],
            feature_columns=nowcast["feature_columns"],
            class_intervals=training["class_intervals"],
            model_dir=output["model_dir"],
            hidden_units=model["hidden_units"],
            batch_size=training["batch_size"],
            epochs=training["epochs"],
            patience=training["patience"],
            learning_rate=training["learning_rate"],
            verbose=training.get("verbose", 1),
            random_seed=training.get("random_seed", 42),
            time_step_minutes=nowcast.get("time_step_minutes"),
            split_percentages=SplitPercentages.from_training_yaml(training),
        )
    if config_class is TestConfig:
        from pathlib import Path

        training_path = Path(raw["training_config"])
        if not training_path.is_absolute():
            training_path = Path(path).resolve().parent / training_path

        train_config = load_yaml(str(training_path), TrainConfig)
        data = raw.get("data", {})
        inputs_dir = data.get("inputs_dir")
        split_file = data.get("split_file")
        if inputs_dir is not None and split_file is not None:
            raise ValueError("Choose either data.inputs_dir or data.split_file.")
        if split_file is not None:
            split_file = str(Path(path).resolve().parent / split_file)

        model_path = raw.get("model_path")
        if model_path is None:
            model_path = os.path.join(
                train_config.model_dir,
                f"nowcast_station_{train_config.target_station}_"
                f"horizon_{train_config.forecast_horizon_in_time_steps}.keras",
            )

        return config_class(
            inputs_dir=inputs_dir,
            model_path=model_path,
            stations=train_config.stations,
            target_station=train_config.target_station,
            target_column=train_config.target_column,
            feature_columns=train_config.feature_columns,
            forecast_horizon_in_time_steps=(
                train_config.forecast_horizon_in_time_steps
            ),
            class_intervals=train_config.class_intervals,
            time_step_minutes=train_config.time_step_minutes,
            split_file=split_file,
        )

    return config_class(**raw)
