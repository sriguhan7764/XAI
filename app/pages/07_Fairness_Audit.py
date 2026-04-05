"""
Fairness Audit — CreditXAI Enterprise
Demographic parity, equal opportunity, equalized odds, disparate impact, predictive parity.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

st.set_page_config(
    page_title="Fairness Audit | CreditXAI",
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
top_nav('07')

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

from fairness.metrics import (
    compute_full_fairness_report,
    plot_fairness_grouped_bars,
    plot_tpr_fpr_grouped,
    plot_cross_model_fairness_matrix,
    PROTECTED_ATTRIBUTES,
)
from fairness.mitigation import MITIGATION_DOCS

# ── PAGE HEADER ─────────────────────────────────────────────────────────────────

page_header(
    'shield',
    'Fairness Audit',
    'Assess demographic parity, equal opportunity, equalized odds, disparate impact, '
    'and predictive parity across protected attribute groups. Identify and understand bias.'
)

# ── CONTROLS ─────────────────────────────────────────────────────────────────────
_fa1, _fa2 = st.columns([4, 3])

model_label_map = {'Logistic Reg.': 'lr', 'Random Forest': 'rf', 'XGBoost': 'xgb', 'LightGBM': 'lgbm'}
available_labels = [lbl for lbl, k in model_label_map.items() if k in models]

with _fa1:
    selected_model_label = st.radio('Model', available_labels, index=0, horizontal=True)
model_key = model_label_map[selected_model_label]
selected_model = models[model_key]

attr_label_map = {
    'Age Group': 'age_group',
    'Sex': 'sex',
    'Employment Level': 'job_level',
}
with _fa2:
    selected_attr_label = st.radio('Protected Attribute', list(attr_label_map.keys()), index=0, horizontal=True)
attr_key = attr_label_map[selected_attr_label]


# ── FAIRNESS COMPUTATION ─────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_fairness(_model_key, _attr_key, _n):
    model = models[_model_key]
    full_report = compute_full_fairness_report(model, X_test, y_test, df_raw_test)
    return full_report


with st.spinner('Computing fairness metrics...'):
    full_report = get_fairness(model_key, attr_key, len(X_test))

if attr_key not in full_report or 'error' in full_report.get(attr_key, {}):
    err = full_report.get(attr_key, {}).get('error', 'Unknown error')
    warning_panel(f'Could not compute fairness for <b>{selected_attr_label}</b>: {err}')
    st.stop()

fairness_result = full_report[attr_key]['metrics']
flags = fairness_result['fairness_flags']

section_divider()

# ── FIVE METRIC CARDS ────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:14px;">'
    'Fairness Metrics</div>',
    unsafe_allow_html=True,
)

dpd = fairness_result['demographic_parity_diff']
eod = fairness_result['equal_opportunity_diff']
eod_tpr = fairness_result['equalized_odds_tpr_diff']
eod_fpr = fairness_result['equalized_odds_fpr_diff']
dir_val = fairness_result['disparate_impact_ratio']
ppd = fairness_result['predictive_parity_diff']

def _fmt(v):
    return f'{v:.4f}' if v is not None else 'N/A'

def _badge(flag):
    if flag:
        return badge('FAIR', 'fair')
    return badge('BIASED', 'biased')

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    fair_class = 'success' if flags['demographic_parity'] else 'danger'
    st.markdown(f'''
    <div class="metric-card {fair_class}">
        <div class="metric-label">Demographic Parity Diff</div>
        <div class="metric-value">{_fmt(dpd)}</div>
        <div style="margin-top:6px;">{_badge(flags["demographic_parity"])}</div>
        <div style="font-size:0.70rem;color:#555d78;margin-top:4px;">Threshold: &lt; 0.10</div>
    </div>
    ''', unsafe_allow_html=True)

with c2:
    fair_class = 'success' if flags['equal_opportunity'] else 'danger'
    st.markdown(f'''
    <div class="metric-card {fair_class}">
        <div class="metric-label">Equal Opportunity Diff</div>
        <div class="metric-value">{_fmt(eod)}</div>
        <div style="margin-top:6px;">{_badge(flags["equal_opportunity"])}</div>
        <div style="font-size:0.70rem;color:#555d78;margin-top:4px;">Threshold: &lt; 0.10</div>
    </div>
    ''', unsafe_allow_html=True)

with c3:
    fair_class = 'success' if flags['equalized_odds'] else 'danger'
    tpr_str = _fmt(eod_tpr)
    fpr_str = _fmt(eod_fpr)
    st.markdown(f'''
    <div class="metric-card {fair_class}">
        <div class="metric-label">Equalized Odds</div>
        <div class="metric-value" style="font-size:1.2rem;">TPR {tpr_str}</div>
        <div style="font-family:JetBrains Mono,monospace;font-size:0.95rem;color:#e8eaf0;margin-top:2px;">FPR {fpr_str}</div>
        <div style="margin-top:6px;">{_badge(flags["equalized_odds"])}</div>
    </div>
    ''', unsafe_allow_html=True)

with c4:
    fair_class = 'success' if flags['disparate_impact'] else 'danger'
    st.markdown(f'''
    <div class="metric-card {fair_class}">
        <div class="metric-label">Disparate Impact Ratio</div>
        <div class="metric-value">{_fmt(dir_val)}</div>
        <div style="margin-top:6px;">{_badge(flags["disparate_impact"])}</div>
        <div style="font-size:0.70rem;color:#555d78;margin-top:4px;">80% Rule: &gt;= 0.80</div>
    </div>
    ''', unsafe_allow_html=True)

with c5:
    fair_class = 'success' if flags['predictive_parity'] else 'danger'
    st.markdown(f'''
    <div class="metric-card {fair_class}">
        <div class="metric-label">Predictive Parity Diff</div>
        <div class="metric-value">{_fmt(ppd)}</div>
        <div style="margin-top:6px;">{_badge(flags["predictive_parity"])}</div>
        <div style="font-size:0.70rem;color:#555d78;margin-top:4px;">Threshold: &lt; 0.10</div>
    </div>
    ''', unsafe_allow_html=True)

section_divider()

# ── VISUALIZATION ROW ────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    f'Group Metrics — {selected_attr_label}</div>',
    unsafe_allow_html=True,
)

vcol1, vcol2 = st.columns(2)

with vcol1:
    fig_bars = plot_fairness_grouped_bars(
        fairness_result,
        metric_key='approval_rate',
        metric_label='Approval Rate',
        title=f'Approval Rate by {selected_attr_label}',
    )
    st.plotly_chart(fig_bars, use_container_width=True)

with vcol2:
    fig_tpr_fpr = plot_tpr_fpr_grouped(
        fairness_result,
        title=f'TPR and FPR by {selected_attr_label}',
    )
    st.plotly_chart(fig_tpr_fpr, use_container_width=True)

section_divider()

# ── BIAS MITIGATION PANEL ────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:14px;">'
    'Bias Mitigation Strategies</div>',
    unsafe_allow_html=True,
)

mit_col1, mit_col2, mit_col3 = st.columns(3)
mit_keys = ['reweighing', 'threshold', 'adversarial']
mit_cols = [mit_col1, mit_col2, mit_col3]

for mit_key, mit_col in zip(mit_keys, mit_cols):
    mit_doc = MITIGATION_DOCS[mit_key]
    pros_html = ''.join(
        f'<li style="color:#2ecc71;margin-bottom:2px;">{p}</li>'
        for p in mit_doc['pros']
    )
    cons_html = ''.join(
        f'<li style="color:#e74c3c;margin-bottom:2px;">{c}</li>'
        for c in mit_doc['cons']
    )
    with mit_col:
        st.markdown(f'''
        <div class="card card-accent" style="height:100%;">
            <div class="card-title">{mit_doc["name"]}</div>
            <div style="color:#8a90a8;font-size:0.80rem;line-height:1.6;margin-bottom:12px;">
                {mit_doc["description"]}
            </div>
            <div style="margin-bottom:8px;">
                <div style="font-family:DM Mono,monospace;font-size:0.70rem;color:#555d78;
                    text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px;">Pros</div>
                <ul style="margin:0;padding-left:16px;font-family:JetBrains Mono,monospace;font-size:0.75rem;">
                    {pros_html}
                </ul>
            </div>
            <div style="margin-bottom:8px;">
                <div style="font-family:DM Mono,monospace;font-size:0.70rem;color:#555d78;
                    text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px;">Cons</div>
                <ul style="margin:0;padding-left:16px;font-family:JetBrains Mono,monospace;font-size:0.75rem;">
                    {cons_html}
                </ul>
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:0.70rem;color:#555d78;
                border-top:1px solid #232736;padding-top:8px;margin-top:8px;">
                {mit_doc["regulatory"]}
            </div>
        </div>
        ''', unsafe_allow_html=True)

section_divider()

# ── FAIRNESS VS ACCURACY SCATTER ─────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Fairness vs. Accuracy Tradeoff — All Models</div>',
    unsafe_allow_html=True,
)

import plotly.graph_objects as go

CHART_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(17,19,24,0.95)',
    font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
    title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
    xaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a', linecolor='#232736'),
    yaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a', linecolor='#232736'),
)

MODEL_COLORS = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}
MODEL_DISPLAY = {'lr': 'Logistic Reg.', 'rf': 'Random Forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM'}


@st.cache_data(show_spinner=False)
def compute_tradeoff_data(_attr_key, _n):
    dpd_vals = {}
    auc_vals = {}
    for k, model in models.items():
        try:
            report = compute_full_fairness_report(model, X_test, y_test, df_raw_test)
            dpd_k = report.get(_attr_key, {}).get('metrics', {}).get('demographic_parity_diff')
            dpd_vals[k] = dpd_k if dpd_k is not None else float('nan')
        except Exception:
            dpd_vals[k] = float('nan')
        try:
            auc_vals[k] = metrics[k]['test']['auc']
        except Exception:
            auc_vals[k] = float('nan')
    return dpd_vals, auc_vals


dpd_vals, auc_vals = compute_tradeoff_data(attr_key, len(X_test))

scatter_fig = go.Figure()

for k in models:
    dpd_v = dpd_vals.get(k, float('nan'))
    auc_v = auc_vals.get(k, float('nan'))
    if not (np.isnan(dpd_v) or np.isnan(auc_v)):
        scatter_fig.add_trace(go.Scatter(
            x=[dpd_v],
            y=[auc_v],
            mode='markers+text',
            name=MODEL_DISPLAY.get(k, k),
            marker=dict(
                size=18,
                color=MODEL_COLORS.get(k, '#8a90a8'),
                line=dict(color='#232736', width=2),
            ),
            text=[MODEL_DISPLAY.get(k, k)],
            textposition='top center',
            textfont=dict(color='#e8eaf0', size=11, family='DM Mono'),
        ))

# Fairness threshold line
scatter_fig.add_vline(
    x=0.10,
    line_color='#f39c12',
    line_dash='dash',
    line_width=1.5,
    annotation_text='Fair threshold (DPD < 0.10)',
    annotation_font=dict(color='#f39c12', size=9),
    annotation_position='top right',
)

# Pareto region annotation
scatter_fig.add_annotation(
    x=0.03, y=max(auc_vals.values()) + 0.005 if auc_vals else 0.85,
    text='Pareto Region<br>(High AUC + Low Bias)',
    font=dict(color='#2ecc71', size=9, family='DM Mono'),
    showarrow=False,
    bgcolor='rgba(13,58,32,0.7)',
    bordercolor='#2ecc71',
    borderwidth=1,
    borderpad=5,
)

scatter_fig.update_layout(
    **CHART_BASE,
    title=f'Fairness vs. Accuracy — DPD ({selected_attr_label}) vs. ROC-AUC',
    xaxis_title=f'Demographic Parity Difference ({selected_attr_label})',
    yaxis_title='ROC-AUC (Test Set)',
    height=420,
    showlegend=False,
)
st.plotly_chart(scatter_fig, use_container_width=True)

section_divider()

# ── CROSS-MODEL FAIRNESS MATRIX ──────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Cross-Model Fairness Matrix</div>',
    unsafe_allow_html=True,
)

info_panel(
    'Demographic Parity Difference for all four models across all three protected attributes. '
    'Green = fair (DPD near 0), Red = biased (DPD near 0.30+). '
    'Use this to select the most equitable model for deployment.'
)


@st.cache_data(show_spinner=False)
def compute_cross_model_matrix(_n):
    return plot_cross_model_fairness_matrix(models, X_test, y_test, df_raw_test)


cross_fig = compute_cross_model_matrix(len(X_test))
st.plotly_chart(cross_fig, use_container_width=True)
