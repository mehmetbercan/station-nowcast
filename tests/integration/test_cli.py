import importlib.util
import shutil
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml
from click.testing import CliRunner

from station_nowcast.cli import main


FIXTURE_PROJECT = Path(__file__).resolve().parents[1] / "fixtures" / "cli_project"
CONFIG_DIR = Path("configs")
MODEL_PATH = Path("models/nowcast_station_21_horizon_2.keras")
SPLIT_DIR = MODEL_PATH.with_suffix(".splits")


class TestForecastCLI(unittest.TestCase):
    def setUp(self):
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        self.runner = CliRunner()
        self.context.enter_context(self.runner.isolated_filesystem())
        shutil.copytree(FIXTURE_PROJECT, Path.cwd(), dirs_exist_ok=True)

    def run_command(self, command, config_name):
        result = self.runner.invoke(
            main, [command, "--config", str(CONFIG_DIR / config_name)], catch_exceptions=False,
        )
        self.assertEqual(result.exit_code, 0, result.output)
        return result.output

    def write_evaluation_config(self, **data_options):
        config = {"training_config": "train.yaml", "data": data_options}
        (CONFIG_DIR / "test.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    def train_with_model_double(self):
        self.run_command("create-events", "create_events.yaml")
        model_class = Mock(name="MLPNowcaster")
        model = model_class.return_value
        model.fit.return_value = SimpleNamespace(history={"loss": [0.5]})
        model.save.side_effect = lambda path: Path(path).write_bytes(b"model fixture")
        model.predict_probabilities.side_effect = lambda X: np.tile([0.75, 0.25], (len(X), 1))
        model_class.load.return_value = model
        self.context.enter_context(patch.dict(sys.modules, {
            "tensorflow": SimpleNamespace(random=SimpleNamespace(set_seed=Mock())),
            "station_nowcast.models.mlp": SimpleNamespace(MLPNowcaster=model_class),
        }))
        self.run_command("train", "train.yaml")
        return model_class

    def test_training_saves_the_rows_used_for_fitting_and_evaluation(self):
        model = self.train_with_model_double().return_value
        train_X, train_y, validation_X, validation_y = model.fit.call_args.args
        for name, features, labels in (
            ("train", train_X, train_y), ("validation", validation_X, validation_y),
        ):
            with self.subTest(split=name), np.load(SPLIT_DIR / f"{name}.npz") as archive:
                np.testing.assert_array_equal(features, archive["X"])
                # Unit rainfall and a two-step lead give a target of sensor + 3.
                np.testing.assert_array_equal(archive["target"], features[:, 0] + 3)
                np.testing.assert_array_equal(labels, archive["target"] >= 16)
        with np.load(SPLIT_DIR / "test.npz") as archive:
            np.testing.assert_array_equal(model.predict_probabilities.call_args.args[0], archive["X"])
        self.assertTrue(MODEL_PATH.is_file())

    def test_evaluation_defaults_to_the_saved_holdout(self):
        model_class = self.train_with_model_double()
        predict = model_class.return_value.predict_probabilities
        predict.reset_mock()
        self.run_command("test", "test.yaml")
        model_class.load.assert_called_once_with(str(MODEL_PATH))
        predict.assert_called_once()
        with np.load(SPLIT_DIR / "test.npz") as archive:
            np.testing.assert_array_equal(predict.call_args.args[0], archive["X"])

    def test_evaluation_resolves_a_split_relative_to_its_config(self):
        predict = self.train_with_model_double().return_value.predict_probabilities
        self.write_evaluation_config(split_file=str(Path("..") / SPLIT_DIR / "validation.npz"))
        predict.reset_mock()
        self.run_command("test", "test.yaml")
        predict.assert_called_once()
        with np.load(SPLIT_DIR / "validation.npz") as archive:
            np.testing.assert_array_equal(predict.call_args.args[0], archive["X"])

    def test_evaluation_reads_station_event_files(self):
        predict = self.train_with_model_double().return_value.predict_probabilities
        self.write_evaluation_config(inputs_dir="events/events_1stations")
        predict.reset_mock()
        self.run_command("test", "test.yaml")
        predict.assert_called_once()
        np.testing.assert_array_equal(predict.call_args.args[0][:, 0], np.arange(34))

    def test_evaluation_rejects_conflicting_input_sources(self):
        self.write_evaluation_config(inputs_dir="events", split_file="test.npz")
        with self.assertRaisesRegex(ValueError, "inputs_dir or data.split_file"):
            self.run_command("test", "test.yaml")

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_mlp_evaluation_reproduces_training_holdout_metrics(self):
        from station_nowcast.models.mlp import MLPNowcaster

        self.run_command("create-events", "create_events.yaml")
        training = self.run_command("train", "train.yaml")
        evaluation = self.run_command("test", "test.yaml")

        holdout_metrics = [line for line in training.splitlines() if line.startswith("- ")]
        evaluation_metrics = [line for line in evaluation.splitlines() if line.startswith("- ")]
        self.assertTrue(any(line.startswith("- ACC:") for line in holdout_metrics))
        self.assertEqual(evaluation_metrics, holdout_metrics)
        with np.load(SPLIT_DIR / "test.npz") as archive:
            features = archive["X"]
        model = MLPNowcaster.load(str(MODEL_PATH))
        probabilities = model.predict_probabilities(features)
        self.assertEqual(probabilities.shape, (len(features), 2))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
