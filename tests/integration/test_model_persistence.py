"""Verify that a trained nowcaster preserves its forecasts on disk."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


class TestMLPModelPersistence(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_mlp_reload_preserves_prediction_probabilities(self):
        from station_nowcast.models.mlp import MLPNowcaster

        rng = np.random.default_rng(42)
        features = rng.random((48, 2)).astype(np.float32)
        labels = (features[:, 0] > features[:, 1]).astype(np.int32)
        held_out = features[40:]
        model = MLPNowcaster(input_size=2, n_classes=2, hidden_units=4, learning_rate=0.01)
        history = model.fit(
            features[:32], labels[:32], features[32:40], labels[32:40],
            epochs=1, batch_size=8, patience=1, verbose=0,
        )
        self.assertGreater(int(model.model.optimizer.iterations.numpy()), 0)
        self.assertTrue(np.isfinite(history.history["loss"][-1]))
        expected = model.predict_probabilities(held_out)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nowcaster.keras"
            model.save(str(path))
            self.assertTrue(path.is_file())
            restored = MLPNowcaster.load(str(path))
            actual = restored.predict_probabilities(held_out)

        self.assertEqual(actual.shape, (len(held_out), 2))
        self.assertTrue(np.all((actual >= 0) & (actual <= 1)))
        np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, equal_nan=False)
