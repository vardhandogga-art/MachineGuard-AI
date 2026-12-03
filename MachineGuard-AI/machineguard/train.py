"""Compare classifiers, tune on validation only, evaluate on held-out test data."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, confusion_matrix)
from .data import FEATURES, TARGET, ROOT, demo_data, download, load_dataset, validate_features


def make_pipeline(model):
    transform = ColumnTransformer([('type', OneHotEncoder(handle_unknown='ignore'), ['Type']),
                                   ('sensors', StandardScaler(), FEATURES[1:])])
    return Pipeline([('preprocess', transform), ('classifier', model)])


def evaluate(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'average_precision': float(average_precision_score(y, probability)),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def train(x, y, output, source):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    x = validate_features(x)
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=.2, random_state=42, stratify=y)
    x_train, x_val, y_train, y_val = train_test_split(x_dev, y_dev, test_size=.25, random_state=42, stratify=y_dev)
    candidates = {'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
                  'Random Forest': RandomForestClassifier(n_estimators=160, min_samples_leaf=3, class_weight='balanced', random_state=42, n_jobs=2)}
    comparison = []
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator).fit(x_train, y_train)
        scores = pipeline.predict_proba(x_val)[:, 1]
        threshold = max(np.linspace(.05, .95, 37), key=lambda t: f1_score(y_val, scores >= t, zero_division=0))
        result = {'model': name, 'threshold': float(threshold), **evaluate(y_val, scores, threshold)}
        comparison.append(result)
        fitted[name] = pipeline
    best = max(comparison, key=lambda r: r['f1'])
    model = fitted[best['model']]
    metrics = {'source': source, 'selected_model': best['model'], 'threshold': best['threshold'],
               'rows': {'train': len(x_train), 'validation': len(x_val), 'test': len(x_test)},
               'test_failure_rate': float(y_test.mean()), 'validation_results': comparison,
               'test_results': evaluate(y_test, model.predict_proba(x_test)[:, 1], best['threshold'])}
    joblib.dump({'model': model, 'threshold': best['threshold'], 'source': source}, output / 'model.joblib')
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--download', action='store_true', help='Download and train on UCI AI4I')
    group.add_argument('--csv', type=Path, help='Train on a local AI4I-format CSV')
    group.add_argument('--demo', action='store_true', help='Train on independent simulated demo records')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts')
    args = parser.parse_args()
    if args.demo:
        df = demo_data()
        x, y, source = df[FEATURES], df[TARGET], 'SIMULATED DEMO (not UCI)'
    else:
        path = download() if args.download else args.csv
        x, y = load_dataset(path)
        source = 'UCI AI4I 2020' if args.download else 'User-provided CSV: ' + path.name
    print(json.dumps(train(x, y, args.output, source), indent=2))


if __name__ == '__main__':
    main()
