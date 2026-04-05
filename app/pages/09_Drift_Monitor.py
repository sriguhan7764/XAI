"""
Drift Monitor — CreditXAI Enterprise
Population Stability Index, feature distribution shifts, Gini stability, score distribution, calibration drift.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

st.set_page_config(
    page_title="Drift Monitor | CreditXAI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

from components.layout import (
    inject_css, page_header, metric_card, badge,
    sidebar_logo, info_panel, warning_panel, section_divider, icon, ICONS,
    top_nav
)

inject_css()
sidebar_logo()
top_nav('09')

import numpy as np
import pandas as pd


# ── DATA LOADING ────────────────────────────────────────────────────────────────

@st.cache_resource
def load_all():
    import joblib
    import json
    models = {}
    for k in ['lr', 'rf', 'xgb', 'lgbm']:
        path = f'models/{k}_model.pkl'
        if os.path.exists(path):
            models[k] = joblib.load(path)
    X_test = pd.read_parquet('data/processed/X_test.parquet')
    X_train = pd.read_parquet('data/processed/X_train.parquet')
    y_test = pd.read_parquet('data/processed/y_test.parquet')['risk']
    y_train = pd.read_parquet('data/processed/y_train.parquet')['risk']
    df_raw_test = pd.read_parquet('data/processed/df_raw_test.parquet')
    with open('data/processed/feature_names.json') as f:
        feature_names = json.load(f)
    with open('models/metrics.json') as f:
        metrics = json.load(f)
    shap_values = {}
    expected_vals = {}
    for k in ['lr', 'rf', 'xgb', 'lgbm']:
        sv_path = f'models/shap_values/{k}_shap.npy'
        ev_path = f'models/shap_values/{k}_expected.npy'
        if os.path.exists(sv_path):
            shap_values[k] = np.load(sv_path)
        if os.path.exists(ev_path):
            expected_vals[k] = float(np.load(ev_path)[0])
    return models, X_train, X_test, y_train, y_test, df_raw_test, feature_names, metrics, shap_values, expected_vals


models, X_train, X_test, y_train, y_test, df_raw_test, feature_names, metrics, shap_values, expected_vals = load_all()

if not models:
    warning_panel("No trained models found. Run <code>make train</code> to generate models before using this page.")
    st.stop()

from monitoring.drift import full_drift_report, plot_psi_table_fig, plot_distribution_comparison, plot_calibration_comparison
from monitoring.stability import plot_gini_stability, plot_score_distribution

# ── PAGE HEADER ─────────────────────────────────────────────────────────────────

page_header(
    'drift',
    'Drift Monitor',
    'Monitor population stability, feature distribution shifts, Gini coefficient stability, '
    'and score distribution changes between training and test datasets.'
)

# ── INFO PANEL — PSI THRESHOLDS ──────────────────────────────────────────────────

info_panel(
    '<b>Population Stability Index (PSI) Thresholds:</b> &nbsp;'
    '<span style="color:#2ecc71;">PSI &lt; 0.10</span> — Stable, no action needed &nbsp;|&nbsp; '
    '<span style="color:#f39c12;">0.10 &le; PSI &lt; 0.25</span> — Monitor closely, consider investigation &nbsp;|&nbsp; '
    '<span style="color:#e74c3c;">PSI &ge; 0.25</span> — Critical drift detected, model retraining recommended'
)

# ── COMPUTE PSI DRIFT REPORT ─────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def compute_drift(_n_train, _n_test):
    return full_drift_report(X_train, X_test, feature_names)


with st.spinner('Computing population stability index for all features...'):
    drift_df = compute_drift(len(X_train), len(X_test))

section_divider()

# ── SUMMARY CARDS ────────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:14px;">'
    'Drift Summary</div>',
    unsafe_allow_html=True,
)

n_critical = int((drift_df['psi'] >= 0.25).sum())
n_warning = int(((drift_df['psi'] >= 0.10) & (drift_df['psi'] < 0.25)).sum())
n_stable = int((drift_df['psi'] < 0.10).sum())

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f'''
    <div class="metric-card danger">
        <div class="metric-label">Critical Features (PSI &ge; 0.25)</div>
        <div class="metric-value" style="color:#e74c3c;">{n_critical}</div>
        <div style="margin-top:6px;font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#e74c3c;">
            Retrain recommended
        </div>
    </div>
    ''', unsafe_allow_html=True)

with c2:
    st.markdown(f'''
    <div class="metric-card warning">
        <div class="metric-label">Warning Features (0.10-0.25)</div>
        <div class="metric-value" style="color:#f39c12;">{n_warning}</div>
        <div style="margin-top:6px;font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#f39c12;">
            Monitor closely
        </div>
    </div>
    ''', unsafe_allow_html=True)

with c3:
    st.markdown(f'''
    <div class="metric-card success">
        <div class="metric-label">Stable Features (PSI &lt; 0.10)</div>
        <div class="metric-value" style="color:#2ecc71;">{n_stable}</div>
        <div style="margin-top:6px;font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#2ecc71;">
            No action required
        </div>
    </div>
    ''', unsafe_allow_html=True)

section_divider()

# ── PSI TABLE ────────────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Feature PSI Table</div>',
    unsafe_allow_html=True,
)

psi_fig = plot_psi_table_fig(drift_df)
st.plotly_chart(psi_fig, use_container_width=True)

section_divider()

# ── FEATURE DISTRIBUTION COMPARISON ─────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Feature Distribution Comparison</div>',
    unsafe_allow_html=True,
)

# Default to most drifted feature
default_feat = drift_df.iloc[0]['feature'] if len(drift_df) > 0 else feature_names[0]
available_feats = [f for f in drift_df['feature'].tolist() if f in X_train.columns and f in X_test.columns]

selected_feature = st.selectbox(
    'Select Feature',
    options=available_feats,
    index=0,
    key='drift_feature_selector',
    help='Features sorted by PSI (most drifted first)',
)

feat_psi_row = drift_df[drift_df['feature'] == selected_feature]
feat_psi = feat_psi_row.iloc[0]['psi'] if not feat_psi_row.empty else 0.0
feat_status = feat_psi_row.iloc[0]['status'] if not feat_psi_row.empty else 'OK'

status_color = {'OK': '#2ecc71', 'WARNING': '#f39c12', 'CRITICAL': '#e74c3c'}.get(feat_status, '#8a90a8')
info_panel(
    f'Feature: <b style="color:#4d9de0;">{selected_feature}</b> — '
    f'PSI: <b style="color:{status_color};">{feat_psi:.4f}</b> — '
    f'Status: <b style="color:{status_color};">{feat_status}</b>'
)

dist_fig = plot_distribution_comparison(
    X_train[selected_feature].dropna().values,
    X_test[selected_feature].dropna().values,
    selected_feature,
    height=380,
)
st.plotly_chart(dist_fig, use_container_width=True)

section_divider()

# ── GINI STABILITY ───────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Gini Coefficient Stability — 5-Fold CV</div>',
    unsafe_allow_html=True,
)

# Build cv_metrics_dict from loaded metrics
cv_metrics_dict = {}
for k in models:
    try:
        cv_data = metrics[k].get('cv', {})
        per_fold_auc = cv_data.get('per_fold_auc', [])
        cv_metrics_dict[k] = {'per_fold_auc': per_fold_auc}
    except Exception:
        cv_metrics_dict[k] = {'per_fold_auc': []}

gini_fig = plot_gini_stability(cv_metrics_dict, height=420)
st.plotly_chart(gini_fig, use_container_width=True)

# Flag models with high Gini std
for k in models:
    per_fold = cv_metrics_dict[k].get('per_fold_auc', [])
    if len(per_fold) >= 2:
        gini_vals = [2 * a - 1 for a in per_fold]
        gini_std = float(np.std(gini_vals))
        if gini_std > 0.05:
            warning_panel(
                f'<b>{k.upper()}</b> shows high Gini instability across folds '
                f'(std = {gini_std:.4f} &gt; 0.05). '
                f'This may indicate overfitting or high sensitivity to training data composition.'
            )

section_divider()

# ── SCORE DISTRIBUTION ───────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Score Distribution — Good vs. Bad Risk</div>',
    unsafe_allow_html=True,
)

score_fig = plot_score_distribution(models, X_test, y_test, height=420)
st.plotly_chart(score_fig, use_container_width=True)

section_divider()

# ── CALIBRATION DRIFT ────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Calibration Drift — Reliability Diagrams</div>',
    unsafe_allow_html=True,
)

info_panel(
    'Calibration curves show whether predicted probabilities match actual event rates. '
    'A well-calibrated model\'s curve follows the diagonal. Deviation indicates '
    'potential drift in the model\'s probability estimates relative to the test distribution.'
)

cal_drift_fig = plot_calibration_comparison(models, X_test, y_test, height=440)
st.plotly_chart(cal_drift_fig, use_container_width=True)
