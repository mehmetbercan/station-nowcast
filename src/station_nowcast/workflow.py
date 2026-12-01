"""Workflows for event creation, MLP training, and independent testing."""

import json
import os

import numpy as np
import pandas as pd
#import tensorflow as tf
from sklearn.model_selection import train_test_split

from .config import CreateEventsConfig, TestConfig, TrainConfig
from .data.event_dataset import EventDatasetCreator
from .data.reader import StationDataReader
from .metrics import calc_metrics, make_class_bins, to_class_indices
from .models.mlp import MLPNowcaster


class EventCreationWorkflow:
    def __init__(self, config: CreateEventsConfig):
        self.creator = EventDatasetCreator(config)

    def run(self) -> str:
        return self.creator.run()


class TrainingWorkflow:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.reader = StationDataReader()

    def run(self):
        import tensorflow as tf

        cfg = self.config
        if cfg.target_station not in [str(station) for station in cfg.stations]:
            raise ValueError("target_station must be included in stations.")

        np.random.seed(cfg.random_seed)
        tf.random.set_seed(cfg.random_seed)

        data = self.reader.load_station_inputs(
            stations=cfg.stations,
            directory=cfg.inputs_dir,
            target_column=cfg.target_column,
            feature_columns=cfg.feature_columns,
        )

        X, y, event_ids, class_means = self._prepare_data(data)
        if len(y) < 10:
            raise ValueError("At least 10 valid samples are required for the 80/10/10 split.")

        # Preserve the original random 80/10/10 train/validation/test split.
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.2, shuffle=True, random_state=cfg.random_seed
        )
        X_validation, X_test, y_validation, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, shuffle=True, random_state=cfg.random_seed
        )

        model = MLPNowcaster(
            input_size=X_train.shape[1],
            n_classes=len(class_means),
            hidden_units=cfg.hidden_units,
            learning_rate=cfg.learning_rate,
        )
        history = model.fit(
            X_train,
            y_train,
            X_validation,
            y_validation,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            patience=cfg.patience,
            verbose=cfg.verbose,
        )

        os.makedirs(cfg.model_dir, exist_ok=True)
        model_path = os.path.join(
            cfg.model_dir,
            f"nowcast_station_{cfg.target_station}_"  
            f"horizon_{cfg.forecast_horizon_in_time_steps}.keras",
        )
        model.save(model_path)

        metadata_path = os.path.splitext(model_path)[0] + ".json"
        metadata = {
            "stations": [str(station) for station in cfg.stations],
            "target_station": str(cfg.target_station),
            "target_column": cfg.target_column,
            "feature_columns": cfg.feature_columns,
            "forecast_horizon_in_time_steps": cfg.forecast_horizon_in_time_steps,
            "class_intervals": cfg.class_intervals,
            "history": history.history,
        }
        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        predictions = model.predict_probabilities(X_test).argmax(axis=1)
        metrics = calc_metrics(y_test, predictions, class_means)
        return model_path, metrics

    def _prepare_data(self, data):
        cfg = self.config
        stations = [str(station) for station in cfg.stations]
        target_station = str(cfg.target_station)

        feature_names = [
            f"{column}_{station}"
            for station in stations
            for column in cfg.feature_columns
        ]
        target_name = f"{cfg.target_column}_{target_station}"
        event_name = f"event_id_{target_station}"

        needed = [*feature_names, target_name, event_name]
        missing = set(needed) - set(data.columns)
        if missing:
            raise ValueError(f"Training inputs are missing columns: {sorted(missing)}")

        # Shift the target within each event so the final sample of an event
        # cannot accidentally use the first target value of the next event.
        future_target = data.groupby(event_name)[target_name].shift(
            -cfg.forecast_horizon_in_time_steps
        )
        valid = future_target.notna()

        inputs = data.loc[valid, feature_names].to_numpy(dtype=float)
        target = future_target.loc[valid].astype(float)
        edges, class_means = make_class_bins(cfg.class_intervals)
        labels, in_range = to_class_indices(target.to_numpy(), edges)

        return inputs[in_range], labels, data.loc[valid].loc[in_range].index, class_means


class TestingWorkflow:
    """Evaluate a saved model against independently prepared event datasets."""

    def __init__(self, config: TestConfig):
        self.config = config
        self.reader = StationDataReader()

    def run(self):
        cfg = self.config
        model = MLPNowcaster.load(cfg.model_path)

        data = self.reader.load_station_inputs(
            stations=cfg.stations,
            directory=cfg.inputs_dir,
            target_column=cfg.target_column,
            feature_columns=cfg.feature_columns,
        )

        stations = [str(station) for station in cfg.stations]
        target_station = str(cfg.target_station)
        feature_names = [
            f"{column}_{station}"
            for station in stations
            for column in cfg.feature_columns
        ]
        target_name = f"{cfg.target_column}_{target_station}"
        event_name = f"event_id_{target_station}"

        future_target = data.groupby(event_name)[target_name].shift(
            -cfg.forecast_horizon_in_time_steps
        )
        valid = future_target.notna()

        X = data.loc[valid, feature_names].to_numpy(dtype=float)
        target = future_target.loc[valid].to_numpy(dtype=float)

        edges, class_means = make_class_bins(cfg.class_intervals)
        y_true, in_range = to_class_indices(target, edges)
        X = X[in_range]

        if len(y_true) == 0:
            raise ValueError("No test targets fall within the configured class intervals.")

        probabilities = model.predict_probabilities(X)
        if probabilities.shape[1] != len(class_means):
            raise ValueError(
                "The number of test classes does not match the saved model output."
            )

        y_pred = probabilities.argmax(axis=1)
        metrics = calc_metrics(y_true, y_pred, class_means)
        return metrics