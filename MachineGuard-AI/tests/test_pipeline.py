import json
import joblib
import pytest
from machineguard.data import FEATURES, TARGET, demo_data, validate_features
from machineguard.train import train
from machineguard.predict import predict

@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp('model')
    df = demo_data(4000)
    metrics = train(df[FEATURES], df[TARGET], path, 'SIMULATED TEST')
    return df, metrics, path


def test_splits_and_metrics(trained):
    _, metrics, path = trained
    assert metrics['rows'] == {'train': 2400, 'validation': 800, 'test': 800}
    assert len(metrics['validation_results']) == 2
    assert sum(map(sum, metrics['test_results']['confusion_matrix'])) == 800
    assert 0 <= metrics['test_results']['f1'] <= 1
    assert json.loads((path / 'metrics.json').read_text()) == metrics


def test_batch_predict(trained):
    df, _, path = trained
    bundle = joblib.load(path / 'model.joblib')
    result = predict(df.head(10), bundle)
    assert len(result) == 10
    assert result['failure_score'].between(0, 1).all()
    assert (result['prediction'].eq('Flagged') == result['failure_score'].ge(bundle['threshold'])).all()
    assert TARGET not in result


def test_missing_and_invalid_columns():
    frame = demo_data(5)
    with pytest.raises(ValueError, match='Missing columns'):
        validate_features(frame.drop(columns='Type'))
    frame.loc[0, 'Type'] = 'X'
    with pytest.raises(ValueError, match='Type must'):
        validate_features(frame)


def test_nonfinite_and_empty():
    frame = demo_data(5)
    frame.loc[0, 'Torque [Nm]'] = float('inf')
    with pytest.raises(ValueError, match='finite'):
        validate_features(frame)
    with pytest.raises(ValueError, match='at least one'):
        validate_features(frame.iloc[:0])
