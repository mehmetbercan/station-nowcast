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
├── configs/
│   └── example.yaml
├── docs/
│   └── usage.md
├── src/
│   └── station_nowcast/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── reader.py
│       │   └── event_dataset.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   └── mlp.py
│       ├── workflow.py
│       └── results.py
└── tests/
    ├── test_reader.py
    ├── test_event_dataset.py
    ├── test_mlp.py
    └── test_workflow.py
```  

## Installation  

```bash
git clone https://github.com/mehmetbercan/station-nowcast.git
cd station-nowcast
python -m pip install .
```  

## Usage  

Run the workflow from the command line:  

```bash
station-nowcast run configs/example.yaml
```  

The workflow can also be used from Python. See [`docs/usage.md`](docs/usage.md)  
for details.  

## Citation  

Citation information will be added when the associated paper is available.  
See [`CITATION.cff`](CITATION.cff).  

## License  

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).  