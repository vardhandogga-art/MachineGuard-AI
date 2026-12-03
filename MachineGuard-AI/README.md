# MachineGuard AI

**Machine learning for industrial machine-failure classification.**

MachineGuard AI is an educational prototype that uses machine sensor readings to flag records associated with equipment failure. It compares two classification algorithms and provides a Streamlit interface for single-record and batch analysis.

> This project is not a safety system, a validated industrial monitoring product, or a forecast of future failure time. Model scores are not calibrated probabilities.

## Features

- Logistic Regression and Random Forest comparison, with class weighting for rare failures.
- Reproducible stratified 60/20/20 train, validation and test split.
- Decision threshold selected on validation F1, not on test data.
- Precision, recall, F1, average precision and confusion matrix reporting.
- Interactive dashboard, CSV upload, input validation and prediction export.
- Command-line training and prediction; automated tests and GitHub Actions workflow.

## Architecture

```mermaid
flowchart LR
    A[Sensor CSV] --> B[Validate features]
    B --> C[Train and compare models]
    C --> D[Validation threshold selection]
    D --> E[Held-out test evaluation]
    D --> F[Saved model]
    F --> G[Streamlit dashboard or CLI]
    G --> H[Classification and CSV export]
```

## Getting started

Install Python 3.11 and open a terminal in this repository. On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m machineguard.train --download
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m machineguard.train --download
python -m streamlit run app.py
```

If the download fails, manually obtain `ai4i2020.csv` from [UCI](https://archive.ics.uci.edu/dataset/601/ai4i), place it in `data/`, and run `python -m machineguard.train --csv data/ai4i2020.csv` using the virtual environment Python. For an offline smoke test after installing dependencies, run `python -m machineguard.train --demo` instead. The demo generator is independent of UCI; its metrics must not be described as AI4I benchmark results.

### Batch prediction without the dashboard

With the virtual environment activated and a model trained:

```bash
python -m machineguard.predict examples/sensor_records.csv
```

The output is `predictions.csv`. The training command produces `artifacts/model.joblib` and `artifacts/metrics.json`. Only load trusted, locally generated model artifacts. The dataset, trained model and local environment are ignored by Git.

## Data and methodology

The intended benchmark is the [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), a 10,000-record **synthetic** dataset published through UCI. See [data attribution](data/README.md).

| Input | Description |
|---|---|
| Type | Product quality category L/M/H |
| Air temperature [K] | Ambient temperature |
| Process temperature [K] | Process temperature |
| Rotational speed [rpm] | Speed |
| Torque [Nm] | Rotational force measure |
| Tool wear [min] | Accumulated wear time |

The binary target is `Machine failure`. Identifiers and failure-mode labels (TWF, HDF, PWF, OSF and RNF) are excluded to prevent direct target leakage. One-hot encoding and scaling are fitted only on training data. Both candidate models use balanced class weights. Candidate thresholds and model choice are determined by validation F1; the selected model is evaluated once on the held-out test split.

## Evaluation

The included [demo metrics](docs/demo_metrics.json) come from a reproducible run using 4,000 independently simulated records, **not** the UCI benchmark. The held-out split contained 800 records and 15 failures. The selected Logistic Regression model obtained:

| Metric | Demo result |
|---|---:|
| Accuracy | 0.970 |
| Precision (failure) | 0.263 |
| Recall (failure) | 0.333 |
| F1 (failure) | 0.294 |
| Average precision | 0.221 |

High accuracy here is misleading because failures are rare: an always-negative classifier would achieve 98.125% accuracy. This prototype misses many failures. The demo demonstrates the pipeline, not industrial reliability. Run on UCI data and report those metrics separately before using benchmark claims on a resume. Random record splits do not establish future-machine generalization; a time- or asset-separated evaluation would be preferable with suitable real-world data.

## Repository structure

```text
MachineGuard-AI/
├── app.py                 # Streamlit interface
├── machineguard/
│   ├── data.py             # Dataset and validation
│   ├── train.py            # Training and evaluation
│   └── predict.py          # Inference and CLI
├── data/README.md          # Dataset attribution
├── docs/
│   ├── demo_metrics.json   # Actual simulated-demo run
│   └── LEARNING_GUIDE.md   # Concepts and extension tasks
├── examples/              # Sample sensor records
├── tests/                 # Automated checks
├── .github/workflows/     # Continuous integration
├── requirements.txt
└── requirements-dev.txt
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Initial verification: four automated tests passed, demo model training and CLI prediction succeeded, and the dashboard passed Python syntax compilation. The Streamlit interface itself and the UCI download/training route have not been run in the creation environment.

## Next improvements

- Add a precision-recall curve and an interactive threshold explorer.
- Compare engineered features such as temperature difference and mechanical power.
- Evaluate on independent datasets or time-separated equipment logs when available.
- Add dashboard integration tests and screenshots after running locally.

## Acknowledgments

The initial project scaffold was generated with AI assistance. Review, run and extend it before presenting it as your own work. Dataset credit belongs to the original UCI dataset author (see `data/README.md`).
