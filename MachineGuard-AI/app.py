"""Streamlit dashboard. Run: python -m streamlit run app.py"""
import json
import joblib
import pandas as pd
import streamlit as st
from machineguard.data import ROOT, FEATURES
from machineguard.predict import predict

st.set_page_config(page_title='MachineGuard AI', page_icon='⚙️', layout='wide')
st.title('⚙️ MachineGuard AI')
st.caption('Industrial sensor classification | Educational prototype')
st.warning('Not validated for industrial safety or operational decisions. Scores are not calibrated probabilities.')
model_path = ROOT / 'artifacts' / 'model.joblib'
if not model_path.exists():
    st.info('Train a model first from the project folder:')
    st.code('python -m machineguard.train --demo\n# Or: python -m machineguard.train --download', language='bash')
    st.stop()

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

bundle = load_model(str(model_path), model_path.stat().st_mtime_ns)
st.info('Model source: ' + bundle['source'])
if bundle['source'].startswith('SIMULATED'):
    st.warning('Demo model: independent simulated data, not UCI or real equipment.')
tab1, tab2, tab3 = st.tabs(['Single prediction', 'Batch analysis', 'Model performance'])
with tab1:
    with st.form('sensor_form'):
        a, b = st.columns(2)
        with a:
            kind = st.selectbox('Product quality type', ['L', 'M', 'H'])
            air = st.number_input('Air temperature (K)', min_value=0.0, value=300.0)
            process = st.number_input('Process temperature (K)', min_value=0.0, value=310.0)
        with b:
            rpm = st.number_input('Rotational speed (rpm)', min_value=0, value=1500)
            torque = st.number_input('Torque (Nm)', min_value=0.0, value=40.0)
            wear = st.number_input('Tool wear (min)', min_value=0, value=100)
        submitted = st.form_submit_button('Analyze record')
    if submitted:
        result = predict(pd.DataFrame([[kind, air, process, rpm, torque, wear]], columns=FEATURES), bundle).iloc[0]
        a, b, c = st.columns(3)
        a.metric('Model classification', result['prediction'])
        b.metric('Failure score', f'{result["failure_score"]:.1%}')
        c.metric('Decision threshold', f'{bundle["threshold"]:.1%}')
        st.progress(float(result['failure_score']))
        st.caption('A flag means the score passed the model threshold; it does not confirm a fault.')
with tab2:
    st.download_button('Download CSV template', (ROOT / 'examples' / 'sensor_records.csv').read_bytes(), 'sensor_records.csv', 'text/csv')
    upload = st.file_uploader('Upload sensor CSV', type=['csv'])
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            if len(frame) > 50000:
                raise ValueError('Upload at most 50,000 rows per batch.')
            result = predict(frame, bundle)
            a, b = st.columns(2)
            a.metric('Records', len(result))
            b.metric('Flagged records', int((result['prediction'] == 'Flagged').sum()))
            st.bar_chart(result['prediction'].value_counts())
            st.dataframe(result, use_container_width=True)
            st.download_button('Export predictions', result.to_csv(index=False), 'predictions.csv', 'text/csv')
        except (ValueError, TypeError, pd.errors.ParserError) as error:
            st.error(str(error))
with tab3:
    metrics_path = ROOT / 'artifacts' / 'metrics.json'
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        st.subheader(metrics['selected_model'] + ' | held-out test set')
        cols = st.columns(4)
        for col, key in zip(cols, ['precision', 'recall', 'f1', 'average_precision']):
            col.metric(key.replace('_', ' ').title(), f'{metrics["test_results"][key]:.3f}')
        st.caption(f'Test failure prevalence: {metrics["test_failure_rate"]:.1%}. Threshold and model selected on validation data only.')
        st.dataframe(pd.DataFrame(metrics['test_results']['confusion_matrix'], index=['Actual 0', 'Actual 1'], columns=['Predicted 0', 'Predicted 1']))
        st.subheader('Validation model comparison')
        st.dataframe(pd.DataFrame(metrics['validation_results']).drop(columns='confusion_matrix'))
    else:
        st.info('No evaluation file found. Train the model again.')
