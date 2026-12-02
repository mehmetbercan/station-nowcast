# Station Nowcast tests

Extract the archive at the root of the Station Nowcast project. Run these commands from that directory with the project installed in the active Python environment.

| What to run | Command |
| --- | --- |
| Full suite | `python -m unittest discover -s tests -v` |
| Unit tests | `python -m unittest discover -s tests/unit -v` |
| Integration tests | `python -m unittest discover -s tests/integration -v` |
| MLP training and reload | `python -m unittest discover -s tests -k mlp -v` |

## Layout

- `unit/` covers forecast timing, split ownership, class boundaries, and precipitation metrics.
- `integration/` covers station files, storm creation, split archives, the CLI, and model persistence.
- `fixtures/` contains synthetic observations and a miniature CLI project with its own CSV and YAML files.

The two MLP tests run when TensorFlow is installed. One exercises `create-events`, `train`, and `test` and checks the reported holdout metrics. The other checks individual prediction probabilities before saving and after reloading a trained MLP.

You can also run an individual test file with pytest:  

```bash
python -m pytest tests/unit/test_metrics.py
```  

To run a specific test method:  

```bash
python -m pytest tests/unit/test_metrics.py::TestPrecipitationMetrics::test_invalid_intervals_are_rejected
```  