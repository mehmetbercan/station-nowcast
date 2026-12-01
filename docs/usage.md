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
station-nowcast create-events --config D:/PROJECTS/station-nowcast/examples/configs/create_events.yaml
```

```yaml
data:
  input_path: "D:/PROJECTS/station-nowcast/examples/inputs/station_data.csv"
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
  directory: "D:/PROJECTS/station-nowcast/examples/outputs/training_inputs"
```  

2. train


```bash
station-nowcast train --config D:/PROJECTS/station-nowcast/examples/configs/train.yaml
```  

```yaml
# samples are joined across stations, so a missing feature at any selected station can exclude that timestamp from training. Choose stations and feature_columns accordingly.
data:
  inputs_dir: "D:/PROJECTS/station-nowcast/examples/outputs/training_inputs/events_2stations"
  stations: [18352, 18186]

nowcast:
  target_station: 18186
  target_column: "cum_pcp"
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
  verbose: 2
  random_seed: 42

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
  model_dir: "D:/PROJECTS/station-nowcast/examples/outputs/models/mlp/v0"
```  

3. test

```bash
station-nowcast test --config D:/PROJECTS/station-nowcast/examples/configs/test.yaml
```  

```yaml
training_config: "train.yaml"

data:
  inputs_dir: "D:/PROJECTS/station-nowcast/examples/outputs/test_inputs"

# Optional: override the model path from the training config.
# model_path: "D:/.../custom_model.keras"
```  
Update the example fields to match the configuration options supported by the tool.  

## Python API  

The workflow can also be called from Python:  

```python
from station_nowcast.config import NowcastConfig
from station_nowcast.workflow import StationNowcastingWorkflow

config = NowcastConfig.from_yaml("configs/example.yaml")
workflow = StationNowcastingWorkflow(config)
result = workflow.test()
```  

Use the returned `result` to inspect or save the predictions, according to the result interface implemented by the project.  

## Outputs  

The workflow is intended to save probabilistic precipitation predictions and any relevant evaluation or run artifacts to the configured output directory. Consult the configuration and model documentation for the exact output format.  

## Troubleshooting  

- Check that the input file path in the configuration exists.  
- Confirm that the input data uses the format and columns expected by the data reader.  
- Ensure the installed command matches the `[project.scripts]` entry in `pyproject.toml`.  