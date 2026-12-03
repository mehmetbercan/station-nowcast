# Usage  

Station Nowcast is intended to support both command-line use and use from Python.  

## Installation  

From the repository root:  

```bash
python -m pip install .
```  

To install the project in editable mode while developing:  

```bash
python -m pip install -e .
```  

## Command line  
```bash
station-nowcast --help
```  

Run a nowcasting workflow with a YAML configuration file:  
The exact fields in the YAML depend on the implementation. Here are the examples for each command: 
1. create-events


```bash
station-nowcast create-events --config D:/PROJECTS/station-nowcast/example/configs/create_events.yaml
```

```yaml
data:
  input_path: "D:/PROJECTS/station-nowcast/example/inputs/station_data.csv"
  stations: [18352, 18186]

  # Column names in the CSV
  timestamp_column: "timestamp"
  station_column: "station_id"
  precipitation_column: "precip"
  feature_columns:
    - "insolationtime"
    - "precip"

events:
  time_step_minutes: 60
  mit_cold_hours: 1 # cold: Oct–Mar
  mit_warm_hours: 2 # warm: Apr–Sep
  global_event_buffer_hours: 1    # adds buffer hour after each event during determination of global events (for all stations)
  event_total_threshold_1h: 1     # for event with total precip smaller than this will be ignored (unit should be same as input unit)
  event_total_threshold_longer: 2 # for event greater than 1hr and with total precip smaller than this variable will be ignored (unit should be same as input unit)

output:
  directory: "D:/PROJECTS/station-nowcast/example/outputs/training_inputs"
```  

2. train


```bash
station-nowcast train --config D:/PROJECTS/station-nowcast/example/configs/train.yaml
```  

```yaml
# samples are joined across stations, so a missing feature at any selected station can exclude that timestamp from training. Choose stations and feature_columns accordingly.
data:
  inputs_dir: "D:/PROJECTS/station-nowcast/example/outputs/training_inputs/events_2stations"
  stations: [18352, 18186]

nowcast:
  target_station: 18186
  target_column: "cum_pcp"
  time_step_minutes: 60  # Optional: it takes from the input csv otherwise.
  forecast_horizon_in_time_steps: 1
  feature_columns:
    - "cum_pcp"
    - "precip"
    - "insolationtime"
    - "cum_hour"

model:
  type: "mlp"
  hidden_units: 20

training:
  batch_size: 32
  epochs: 600
  patience: 50
  learning_rate: 0.001
  verbose: 1
  random_seed: 42
  split_percentages:
    train: 80
    validation: 10
    test: 10

  # Aim for class intervals that distribute cumulative precipitation evenly.
  class_intervals:
    - [0, 2]
    - [2, 5]
    - [5, 8]
    - [8, 12]
    - [12, 18]
    - [18, 25]
    - [25, 32]
    - [32, 160]

output:
  model_dir: "D:/PROJECTS/station-nowcast/example/outputs/models/mlp/v0"
```  

Training pairs each input with the observation in the same event exactly
`time_step_minutes × forecast_horizon_in_time_steps` minutes later. 

Training shuffles forecast pairs using `training.random_seed` and aims for an
80/10/10 sample split. 

3. test

```bash
station-nowcast test --config D:/PROJECTS/station-nowcast/example/configs/test.yaml
```

```yaml
training_config: "train.yaml"
```

By default this evaluates `test.npz` in the model's sibling `.splits` directory.
For another archive, set `data.split_file` to an absolute path or a path relative
to the test YAML. To evaluate a separate directory of station event files, set
`data.inputs_dir`. The existing `model_path` override is also supported.

The three compressed NumPy files (`train.npz`, `validation.npz`, `test.npz`)
are self-contained. Each stores model inputs (`X`, float32), the observed future
value (`target`, float64), the input timestamp (`input_time`, datetime64) and
JSON metadata (`schema`) with feature order, target name, class intervals,
cadence and forecast horizon. Timezone-aware input times are stored in UTC;
timezone-naive times retain their original clock values. To read one:

```python
import json
import numpy as np

with np.load("test.npz", allow_pickle=False) as data:
    schema = json.loads(data["schema"].item())
    lead = schema["time_step_minutes"] * schema["forecast_horizon_in_time_steps"]
    target_time = data["input_time"] + np.timedelta64(lead, "m")
    X, observed = data["X"], data["target"]
```

## Python API  

The workflow can also be called from Python:  

```python
from station_nowcast.config import TestConfig, load_yaml
from station_nowcast.workflow import TestingWorkflow

config = load_yaml("example/configs/test.yaml", TestConfig)
metrics = TestingWorkflow(config).run()
```  

## Outputs  

The workflow is intended to save probabilistic precipitation predictions and any relevant evaluation or run artifacts to the configured output directory. Consult the configuration for the exact output format.  

## Troubleshooting

- Check that the input file path in the configuration exists.  
- Confirm that the input data uses the format and columns expected by the data reader.  
- Ensure the installed command matches the `[project.scripts]` entry in `pyproject.toml`.  