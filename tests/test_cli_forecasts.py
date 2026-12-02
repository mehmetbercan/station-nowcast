import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml
from click.testing import CliRunner

from station_nowcast.cli import main


class ForecastCommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.runner = CliRunner()
        events = self.root / "events"
        csv = self.root / "observations.csv"
        pd.DataFrame({
            "time": pd.date_range("2024-06-01", periods=36, freq="15min", tz="UTC"),
            "station": 21, "rain": 1.0, "sensor": np.arange(36),
        }).to_csv(csv, index=False)
        self.create_config = self.write_yaml("create.yaml", {
            "data": {"input_path": str(csv), "stations": [21], "timestamp_column": "time",
                     "station_column": "station", "precipitation_column": "rain",
                     "feature_columns": ["sensor"]},
            "events": {"time_step_minutes": 15, "mit_cold_hours": 1, "mit_warm_hours": 2,
                       "global_event_buffer_hours": 0, "event_total_threshold_1h": 0,
                       "event_total_threshold_longer": 0},
            "output": {"directory": str(events)},
        })
        self.event_dir = events / "events_1stations"
        models = self.root / "models"
        self.model_path = models / "nowcast_station_21_horizon_2.keras"
        self.split_dir = self.model_path.with_suffix(".splits")
        self.train_config = self.write_yaml("train.yaml", {
            "data": {"inputs_dir": str(self.event_dir), "stations": [21]},
            "nowcast": {"target_station": 21, "target_column": "cum_pcp",
                        "feature_columns": ["sensor"], "forecast_horizon_in_time_steps": 2},
            "model": {"type": "mlp", "hidden_units": 4},
            "training": {"epochs": 1, "batch_size": 8, "patience": 1, "learning_rate": 0.001,
                         "verbose": 0, "random_seed": 42, "class_intervals": [[0, 16], [16, 40]]},
            "output": {"model_dir": str(models)},
        })
        self.test_config = self.write_yaml("test.yaml", {"training_config": "train.yaml"})

    def write_yaml(self, name, contents):
        path = self.root / name
        path.write_text(yaml.safe_dump(contents), encoding="utf-8")
        return path

    def invoke(self, command, config):
        result = self.runner.invoke(main, [command, "-c", str(config)], catch_exceptions=False)
        self.assertEqual(result.exit_code, 0, result.output)
        return result.output

    def test_train_and_test_consume_their_respective_saved_arrays(self):
        self.invoke("create-events", self.create_config)
        model_class = Mock()
        model = model_class.return_value
        model.fit.return_value = SimpleNamespace(history={"loss": [0.5]})
        model.save.side_effect = lambda path: Path(path).write_bytes(b"test model")
        model.predict_probabilities.side_effect = lambda X: np.tile([0.75, 0.25], (len(X), 1))
        model_class.load.return_value = model
        modules = {
            "tensorflow": SimpleNamespace(random=SimpleNamespace(set_seed=Mock())),
            "station_nowcast.models.mlp": SimpleNamespace(MLPNowcaster=model_class),
        }
        with patch.dict(sys.modules, modules):
            self.invoke("train", self.train_config)
            X_train, y_train, X_val, y_val = model.fit.call_args.args
            for name, X, labels in (("train", X_train, y_train), ("validation", X_val, y_val)):
                with self.subTest(split=name), np.load(self.split_dir / f"{name}.npz") as archive:
                    np.testing.assert_array_equal(X, archive["X"])
                    np.testing.assert_array_equal(archive["target"], X[:, 0] + 3)
                    np.testing.assert_array_equal(labels, archive["target"] >= 16)

            with np.load(self.split_dir / "test.npz") as archive:
                held_out = archive["X"]
            np.testing.assert_array_equal(model.predict_probabilities.call_args.args[0], held_out)
            model.predict_probabilities.reset_mock()
            self.invoke("test", self.test_config)
            model.predict_probabilities.assert_called_once()
            np.testing.assert_array_equal(model.predict_probabilities.call_args.args[0], held_out)
            model_class.load.assert_called_with(str(self.model_path))
            self.assertTrue(self.model_path.is_file())

            # Resolve a split relative to its YAML even when the process is elsewhere.
            override = self.write_yaml("validation.yaml", {
                "training_config": "train.yaml",
                "data": {"split_file": str((self.split_dir / "validation.npz").relative_to(self.root))},
            })
            self.invoke("test", override)
            np.testing.assert_array_equal(model.predict_probabilities.call_args.args[0], X_val)

            independent = self.write_yaml("station-events.yaml", {
                "training_config": "train.yaml", "data": {"inputs_dir": str(self.event_dir)},
            })
            self.invoke("test", independent)
            np.testing.assert_array_equal(model.predict_probabilities.call_args.args[0][:, 0], np.arange(34))

    def test_ambiguous_test_input_is_rejected(self):
        config = self.write_yaml("ambiguous.yaml", {
            "training_config": "train.yaml",
            "data": {"inputs_dir": "events", "split_file": "test.npz"},
        })
        with self.assertRaisesRegex(ValueError, "inputs_dir or data.split_file"):
            self.invoke("test", config)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_real_model_trains_reloads_and_reproduces_holdout_metrics(self):
        from station_nowcast.models.mlp import MLPNowcaster

        self.invoke("create-events", self.create_config)
        training = self.invoke("train", self.train_config)
        testing = self.invoke("test", self.test_config)
        training_metrics = [line for line in training.splitlines() if line.startswith("- ")]
        testing_metrics = [line for line in testing.splitlines() if line.startswith("- ")]
        self.assertTrue(any(line.startswith("- ACC:") for line in training_metrics))
        self.assertEqual(training_metrics, testing_metrics)
        with np.load(self.split_dir / "test.npz") as archive:
            X = archive["X"]
        probabilities = MLPNowcaster.load(str(self.model_path)).predict_probabilities(X)
        self.assertEqual(probabilities.shape, (len(X), 2))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
