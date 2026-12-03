"""Workflows for event creation, MLP training, and independent testing."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .config import CreateEventsConfig, SplitPercentages, TestConfig, TrainConfig
from .data.event_dataset import EventDatasetCreator
from .data.reader import StationDataReader
from .metrics import calc_metrics, make_class_bins, to_class_indices


class EventCreationWorkflow:
    def __init__(self, config: CreateEventsConfig):
        self.creator = EventDatasetCreator(config)

    def run(self) -> str:
        return self.creator.run()


def _schema(cfg, minutes):
    return {
        "features": [f"{column}_{station}" for station in cfg.stations
                     for column in cfg.feature_columns],
        "target": f"{cfg.target_column}_{cfg.target_station}",
        "time_step_minutes": minutes,
        "forecast_horizon_in_time_steps": cfg.forecast_horizon_in_time_steps,
        "class_intervals": [list(interval) for interval in cfg.class_intervals],
    }


def _step_minutes(data, event_column, configured):
    recorded = data.attrs.get("time_step_minutes")
    if configured is not None and recorded is not None and configured != recorded:
        raise ValueError("nowcast.time_step_minutes differs from the event file cadence.")
    if configured is None:
        configured = recorded
    if configured is not None:
        if type(configured) is not int or configured <= 0:
            raise ValueError("time_step_minutes must be a positive integer.")
        return configured

    # Older configs omit the cadence. Event creation writes the complete grid.
    deltas = data.index.to_series().groupby(data[event_column]).diff().dropna().unique()
    if len(deltas) == 1:
        minutes = deltas[0] / pd.Timedelta(minutes=1)
        if minutes >= 1 and float(minutes).is_integer():
            return int(minutes)
    raise ValueError("Set nowcast.time_step_minutes to the cadence used by create-events.")


def _disjoint_seeds(order, starts, lead, required):
    """Find one pair per active split without reusing input or target times."""
    used = set()
    seeds = []
    for i in order:
        start = int(starts[i])
        end = start + lead
        if start in used or end in used:
            continue
        used.update((start, end))
        seeds.append(i)
        if len(seeds) == required:
            break
    return seeds


@dataclass
class ForecastSamples:
    X: np.ndarray
    target: np.ndarray
    input_time: np.ndarray
    schema: dict

    @classmethod
    def from_events(cls, cfg, reader):
        horizon = cfg.forecast_horizon_in_time_steps
        if type(horizon) is not int or horizon < 1:
            raise ValueError("forecast_horizon_in_time_steps must be a positive integer.")
        data = reader.load_station_inputs(
            stations=cfg.stations, directory=cfg.inputs_dir,
            target_column=cfg.target_column, feature_columns=cfg.feature_columns,
            keep_missing=True,
        ).sort_index()
        if (not isinstance(data.index, pd.DatetimeIndex)
                or not data.index.is_unique or data.index.hasnans):
            raise ValueError("Event inputs require unique, valid timestamps.")

        event = f"event_id_{cfg.target_station}"
        step = _step_minutes(data, event, cfg.time_step_minutes)
        schema = _schema(cfg, step)
        target_times = data.index + pd.Timedelta(minutes=step * horizon)
        future = data[[schema["target"], event]].reindex(target_times)
        future.index = data.index
        predictors = data[schema["features"]]
        observed = future[schema["target"]]
        edges, _ = make_class_bins(cfg.class_intervals)
        _, in_range = to_class_indices(observed.to_numpy(), edges)
        valid = (data[event].notna() & data[event].eq(future[event])
                 & predictors.notna().all(axis=1) & in_range)

        return cls(
            predictors.loc[valid].to_numpy(dtype=np.float32),
            observed.loc[valid].to_numpy(dtype=np.float64),
            data.index[valid].to_numpy(dtype="datetime64[ns]"),
            schema,
        )

    def labels(self):
        edges, _ = make_class_bins(self.schema["class_intervals"])
        labels, valid = to_class_indices(self.target, edges)
        if not valid.all():
            raise ValueError("Split contains targets outside the configured classes.")
        return labels

    def split(self, seed, percentages=SplitPercentages()):
        """Shuffle forecast pairs and give each timestamp exactly one split owner."""
        active = {name: share for name, share in asdict(percentages).items() if share > 0}
        weights = np.array(list(active.values()), dtype=float) / 100
        n = len(self.target)
        order = np.random.default_rng(seed).permutation(n)
        starts = self.input_time.astype("datetime64[ns]").astype(np.int64)
        lead = pd.Timedelta(minutes=self.schema["time_step_minutes"]
                            * self.schema["forecast_horizon_in_time_steps"]).value
        owners = {}
        assignment = np.full(n, -1, dtype=np.int8)
        counts = np.zeros(len(active), dtype=int)
        seeds = _disjoint_seeds(order, starts, lead, len(active))
        if len(seeds) < len(active):
            # At a fixed lead the pairs form chains. Starting at the earliest
            # end of each chain yields the maximum number of disjoint pairs.
            seeds = _disjoint_seeds(np.argsort(starts), starts, lead, len(active))
        if len(seeds) < len(active):
            raise ValueError("Too few forecast pairs with distinct timestamps for the requested splits.")

        for split_id, i in enumerate(seeds):
            start = int(starts[i])
            end = start + lead
            owners[start] = owners[end] = split_id
            assignment[i] = split_id
            counts[split_id] += 1

        for i in order:
            if assignment[i] >= 0:
                continue
            start = int(starts[i])
            end = start + lead
            left, right = owners.get(start), owners.get(end)
            if left is not None and right is not None and left != right:
                continue
            owner = left if left is not None else right
            if owner is None:
                # Neither endpoint is reserved. Favor the most underfilled split.
                owner = int(np.argmax(weights * (counts.sum() + 1) - counts))
            owners[start] = owners[end] = owner
            assignment[i] = owner
            counts[owner] += 1

        splits = {}
        for owner, name in enumerate(active):
            rows = order[assignment[order] == owner]
            splits[name] = ForecastSamples(
                self.X[rows], self.target[rows], self.input_time[rows], self.schema,
            )
        return splits

    def save(self, path):
        """Save model inputs, original targets and one timestamp per forecast."""
        # Integer seconds compress well for station grids. Preserve sub-second
        # timestamps when the source contains them.
        seconds = self.input_time.astype("datetime64[s]")
        times = seconds if np.array_equal(seconds, self.input_time) else self.input_time
        np.savez_compressed(path, X=self.X, target=self.target, input_time=times,
                            schema=json.dumps(self.schema, separators=(",", ":")))

    @classmethod
    def load(cls, path, cfg):
        with np.load(path, allow_pickle=False) as archive:
            schema = json.loads(archive["schema"].item())
            minutes = schema["time_step_minutes"]
            if type(minutes) is not int or minutes <= 0:
                raise ValueError("Invalid cadence in split archive.")
            expected = _schema(cfg, minutes if cfg.time_step_minutes is None else cfg.time_step_minutes)
            if schema != expected:
                raise ValueError(
                    "Split features, target, lead time or classes differ from the test configuration."
                )
            samples = cls(archive["X"], archive["target"], archive["input_time"], schema)
        n = len(samples.target)
        if (samples.target.shape != (n,) or samples.input_time.shape != (n,)
                or samples.X.shape != (n, len(schema["features"]))):
            raise ValueError("Split archive contains inconsistent array dimensions.")
        return samples


class TrainingWorkflow:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.reader = StationDataReader()

    def prepare_splits(self):
        cfg = self.config
        if str(cfg.target_station) not in [str(station) for station in cfg.stations]:
            raise ValueError("target_station must be included in stations.")
        samples = ForecastSamples.from_events(cfg, self.reader)
        return samples.split(cfg.random_seed, cfg.split_percentages)

    def run(self):
        import tensorflow as tf
        from .models.mlp import MLPNowcaster

        cfg = self.config
        np.random.seed(cfg.random_seed)
        tf.random.set_seed(cfg.random_seed)
        splits = self.prepare_splits()
        train = splits["train"]
        validation = splits.get("validation")
        test = splits.get("test")
        _, class_means = make_class_bins(cfg.class_intervals)
        model = MLPNowcaster(
            input_size=train.X.shape[1], n_classes=len(class_means),
            hidden_units=cfg.hidden_units, learning_rate=cfg.learning_rate,
        )
        history = model.fit(
            train.X, train.labels(),
            validation.X if validation is not None else None,
            validation.labels() if validation is not None else None,
            epochs=cfg.epochs, batch_size=cfg.batch_size, patience=cfg.patience, verbose=cfg.verbose,
        )
        metrics = {}
        if test is not None:
            predictions = model.predict_probabilities(test.X).argmax(axis=1)
            metrics = calc_metrics(test.labels(), predictions, class_means)

        output = Path(cfg.model_dir)
        output.mkdir(parents=True, exist_ok=True)
        model_path = output / (
            f"nowcast_station_{cfg.target_station}_horizon_{cfg.forecast_horizon_in_time_steps}.keras"
        )
        split_dir = model_path.with_suffix(".splits")
        metadata = {
            "stations": [str(station) for station in cfg.stations],
            "target_station": str(cfg.target_station),
            "target_column": cfg.target_column,
            "feature_columns": cfg.feature_columns,
            "forecast_horizon_in_time_steps": cfg.forecast_horizon_in_time_steps,
            "time_step_minutes": train.schema["time_step_minutes"],
            "class_intervals": cfg.class_intervals,
            "split_percentages": asdict(cfg.split_percentages),
            "split_counts": {name: len(splits[name].target) if name in splits else 0
                             for name in asdict(cfg.split_percentages)},
            "random_seed": cfg.random_seed,
            "history": history.history,
        }
        with TemporaryDirectory(dir=output) as temp:
            staging = Path(temp)
            model.save(str(staging / model_path.name))
            metadata_path = model_path.with_suffix(".json")
            (staging / metadata_path.name).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            for name, samples in splits.items():
                samples.save(staging / f"{name}.npz")
            split_dir.mkdir(exist_ok=True)
            for name in splits:
                os.replace(staging / f"{name}.npz", split_dir / f"{name}.npz")
            for name in ("validation", "test"):
                if name not in splits:
                    (split_dir / f"{name}.npz").unlink(missing_ok=True)
            os.replace(staging / metadata_path.name, metadata_path)
            os.replace(staging / model_path.name, model_path)
        return str(model_path), metrics


class TestingWorkflow:
    """Evaluate an archived split or independent station event inputs."""

    def __init__(self, config: TestConfig):
        self.config = config
        self.reader = StationDataReader()

    def run(self):
        from .models.mlp import MLPNowcaster

        cfg = self.config
        if cfg.inputs_dir is not None:
            samples = ForecastSamples.from_events(cfg, self.reader)
        else:
            path = cfg.split_file or Path(cfg.model_path).with_suffix(".splits") / "test.npz"
            if cfg.split_file is None and not path.is_file():
                raise FileNotFoundError(
                    "No internal test archive. Set data.inputs_dir in the test YAML "
                    "to the event files for your separate test period, or set data.split_file."
                )
            samples = ForecastSamples.load(path, cfg)
        if not len(samples.target):
            raise ValueError("No valid test targets fall within the configured class intervals.")
        labels = samples.labels()
        _, class_means = make_class_bins(cfg.class_intervals)
        model = MLPNowcaster.load(cfg.model_path)
        probabilities = model.predict_probabilities(samples.X)
        if probabilities.shape[1] != len(class_means):
            raise ValueError("The number of test classes does not match the saved model output.")
        return calc_metrics(labels, probabilities.argmax(axis=1), class_means)
