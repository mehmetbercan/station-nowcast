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

Run a nowcasting workflow with a YAML configuration file:  

```bash
station-nowcast run configs/example.yaml
```  

The configuration file specifies the input data, event-based accumulation settings, model parameters, and output location. The exact fields depend on the implementation. For example:  

```yaml
data:
  input_path: "path/to/station_data.csv"

nowcast:
  input_accumulation: "event_based"
  forecast_horizon: 1

model:
  type: "mlp"

output:
  directory: "outputs/"
```  

Update the example fields to match the configuration options supported by the tool.  

## Python API  

The workflow can also be called from Python:  

```python
from station_nowcast.config import NowcastConfig
from station_nowcast.workflow import StationNowcastingWorkflow

config = NowcastConfig.from_yaml("configs/example.yaml")
workflow = StationNowcastingWorkflow(config)
result = workflow.run()
```  

Use the returned `result` to inspect or save the predictions, according to the result interface implemented by the project.  

## Outputs  

The workflow is intended to save probabilistic precipitation predictions and any relevant evaluation or run artifacts to the configured output directory. Consult the configuration and model documentation for the exact output format.  

## Troubleshooting  

- Check that the input file path in the configuration exists.  
- Confirm that the input data uses the format and columns expected by the data reader.  
- Ensure the installed command matches the `[project.scripts]` entry in `pyproject.toml`.  