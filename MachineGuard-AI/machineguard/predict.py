"""Shared prediction logic for the CLI and dashboard."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from .data import ROOT, validate_features


def predict(frame, bundle):
    features = validate_features(frame)
    scores = bundle['model'].predict_proba(features)[:, 1]
    result = features.copy()
    result['failure_score'] = scores
    result['prediction'] = ['Flagged' if s >= bundle['threshold'] else 'Not flagged' for s in scores]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT / 'artifacts' / 'model.joblib')
    parser.add_argument('--output', type=Path, default=ROOT / 'predictions.csv')
    args = parser.parse_args()
    # Only load model artifacts you generated yourself or otherwise trust.
    bundle = joblib.load(args.model)
    result = predict(pd.read_csv(args.csv), bundle)
    result.to_csv(args.output, index=False)
    print(f'{len(result)} predictions written to {args.output} ({bundle["source"]})')


if __name__ == '__main__':
    main()
