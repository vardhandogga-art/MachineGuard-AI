"""Load the public AI4I dataset or generate independent demo records."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd

FEATURES = ['Type', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
TARGET = 'Machine failure'
URL = 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip'
ROOT = Path(__file__).resolve().parents[1]


def download(path=ROOT / 'data' / 'ai4i2020.csv'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=60) as response:
        with ZipFile(BytesIO(response.read())) as archive:
            path.write_bytes(archive.read('ai4i2020.csv'))
    return path


def demo_data(n=4000, seed=42):
    """Independent simulation, not UCI data or real machine measurements."""
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2, n)
    process = air + rng.normal(10, 1.3, n)
    speed = np.clip(rng.normal(1500, 200, n), 600, 3000)
    torque = np.clip(rng.normal(40, 10, n), 5, 90)
    wear = rng.integers(0, 250, n)
    types = rng.choice(['L', 'M', 'H'], n, p=[.5, .3, .2])
    logit = -5.6 + .055 * (torque - 40) + .021 * (wear - 100) + .004 * (1500 - speed) + .28 * (10 - (process-air))
    p = 1 / (1 + np.exp(-logit))
    label = rng.binomial(1, p)
    return pd.DataFrame(dict(zip(FEATURES + [TARGET], [types, air, process, speed, torque, wear, label])))


def validate_features(frame):
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    clean = frame[FEATURES].copy()
    if clean.empty:
        raise ValueError('Provide at least one sensor record.')
    if not clean['Type'].isin(['L', 'M', 'H']).all():
        raise ValueError('Type must be L, M or H.')
    for col in FEATURES[1:]:
        clean[col] = pd.to_numeric(clean[col], errors='raise')
        if not np.isfinite(clean[col]).all() or (clean[col] < 0).any():
            raise ValueError(f'{col} must contain finite non-negative values.')
    return clean


def load_dataset(path):
    frame = pd.read_csv(path)
    x = validate_features(frame)
    if TARGET not in frame or not frame[TARGET].isin([0, 1]).all():
        raise ValueError('Machine failure must contain binary labels (0 or 1).')
    return x, frame[TARGET].astype(int)
