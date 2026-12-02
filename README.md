# Station Nowcast  

A Python tool for creating probabilistic AI models for station-based precipitation  
nowcasting. It uses event-based precipitation accumulations as input to predict  
future precipitation.  

The initial version focuses on an MLP model and station data. The tool is designed  
to be usable both from the command line and as a Python package.  

## Project structure  

```text
station-nowcast/
├── pyproject.toml
├── README.md
├── LICENSE
├── CITATION.cff
├── example/
│   ├── configs/
│   │    ├── create_events.yaml
│   │    ├── test.yaml
│   │    └── train.yaml
│   ├── inputs/
│   │    └── station_data.csv
│   └── outputs/
├── docs/
│   └── usage.md
├── src/
│   └── station_nowcast/
│      ├── __init__.py
│      ├── cli.py                 # create-events, train, test commands
│      ├── config.py
│      ├── workflow.py            # coordinates the tool's operations
│      ├── data/
│      │   ├── __init__.py
│      │   ├── reader.py          # reads standard-format precipitation data
│      │   └── event_dataset.py   # creates event-based MLP inputs
│      ├── models/
│      │   ├── __init__.py
│      │   └── mlp.py             # builds, trains, saves, and loads the MLP
│      └── metrics.py             # evaluates test predictions
└── tests/
    ├── test_cli_forecasts.py
    ├── test_forecast_splits.py
    ├── test_precipitation_metrics.py
    ├── test_shared_rain_events.py
    └── test_station_inputs.py
```  

## Installation  
If you’re new to Python, please read [**Help for Novice Users.md**](docs/Help%20for%20Novice%20Users.md) first.  
Please make sure to install Python 3.10, as it is currently the only supported version for TensorFlow.
```bash
git clone https://github.com/mehmetbercan/station-nowcast.git
cd station-nowcast
python -m pip install .
```  

## Usage  

Run the workflow from the command line:  

```bash
station-nowcast train --config D:/PROJECTS/station-nowcast/example/configs/train.yaml
```  

The workflow can also be used from Python. See [`docs/usage.md`](docs/usage.md)  
for details.  

## Citation  

Citation information will be added when the associated paper is available.  
See [`CITATION.cff`](CITATION.cff).  

## License  

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).  