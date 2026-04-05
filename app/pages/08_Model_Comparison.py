"""
Model Comparison — CreditXAI Enterprise
Side-by-side comparison of all four models across performance, calibration, and XAI capability metrics.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

st.set_page_config(
    page_title="Model Comparison | CreditXAI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

from components.layout import (
    inject_css, page_header, metric_card, badge,
    sidebar_logo, info_panel, warning_panel, section_divider, icon, ICONS,
    top_nav
)
from components.charts import (
    plot_roc_curves, plot_pr_curves, plot_calibration_curves, plot_confusion_matrices,
    MODEL_NAMES, MODEL_COLORS,
)

inject_css()
sidebar_logo()
top_nav('08')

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

# ── PAGE HEADER ─────────────────────────────────────────────────────────────────

page_header(
    'compare',
    'Model Comparison',
    'Comprehensive side-by-side evaluation of Logistic Regression, Random Forest, '
    'XGBoost, and LightGBM across performance, calibration, fairness, and XAI capability.'
)

METRIC_COLS = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'gini', 'brier', 'ks']
METRIC_LABELS = {
    'accuracy': 'Accuracy',
    'precision': 'Precision',
    'recall': 'Recall',
    'f1': 'F1',
    'auc': 'AUC',
    'gini': 'Gini',
    'brier': 'Brier',
    'ks': 'KS',
}
# Map display metric names → actual keys in metrics.json
METRIC_KEY_MAP = {
    'accuracy': 'accuracy',
    'precision': 'precision_macro',
    'recall': 'recall_macro',
    'f1': 'f1_macro',
    'auc': 'roc_auc',
    'gini': 'gini',
    'brier': 'brier_score',
    'ks': 'ks_statistic',
}
# Map display names → cv_metrics keys
CV_KEY_MAP = {
    'accuracy': ('accuracy_mean', 'accuracy_std'),
    'f1': ('f1_mean', 'f1_std'),
    'auc': ('auc_mean', 'auc_std'),
    'gini': ('gini_mean', 'gini_std'),
}
# For Brier, lower is better; for others, higher is better
LOWER_BETTER = {'brier'}

section_divider()

# ── METRICS SUMMARY TABLE ────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:14px;">'
    'Performance Summary</div>',
    unsafe_allow_html=True,
)

# Gather test and CV metrics
model_keys = list(models.keys())

def get_metric(key, metric):
    try:
        actual_key = METRIC_KEY_MAP.get(metric, metric)
        return metrics['test_metrics'][key].get(actual_key)
    except Exception:
        return None

def get_cv_metric(key, metric):
    try:
        mk, sk = CV_KEY_MAP.get(metric, (f'{metric}_mean', f'{metric}_std'))
        cv = metrics['cv_metrics'].get(key, {})
        return cv.get(mk), cv.get(sk)
    except Exception:
        return None, None

# Find best value per column
best_vals = {}
for m in METRIC_COLS:
    vals = [v for k in model_keys if (v := get_metric(k, m)) is not None]
    if vals:
        best_vals[m] = min(vals) if m in LOWER_BETTER else max(vals)
    else:
        best_vals[m] = None

rows_html = ''
for k in model_keys:
    row_cells = f'<td style="color:#e8eaf0;font-family:DM Mono,monospace;">{MODEL_NAMES.get(k, k)}</td>'
    for m in METRIC_COLS:
        val = get_metric(k, m)
        cv_mean, cv_std = get_cv_metric(k, m)
        if val is None:
            row_cells += '<td class="num" style="color:#555d78;">—</td>'
            continue
        is_best = (best_vals[m] is not None and abs(val - best_vals[m]) < 1e-9)
        cell_color = '#4d9de0' if is_best else '#e8eaf0'
        fw = 'font-weight:600;' if is_best else ''
        cv_sub = f'<div style="font-size:0.68rem;color:#555d78;margin-top:2px;">{cv_mean:.3f} ± {cv_std:.3f}</div>' if (cv_mean is not None and cv_std is not None) else ''
        row_cells += f'<td class="num" style="color:{cell_color};{fw}">{val:.4f}{cv_sub}</td>'
    rows_html += f'<tr>{row_cells}</tr>'

header_html = '<tr><th>Model</th>' + ''.join(f'<th style="text-align:right;">{METRIC_LABELS[m]}</th>' for m in METRIC_COLS) + '</tr>'

table_html = f'<div style="overflow-x:auto;border:1px solid #232736;border-radius:6px;"><table class="data-table" style="width:100%;"><thead>{header_html}</thead><tbody>{rows_html}</tbody></table><div style="padding:8px 14px;font-family:JetBrains Mono,monospace;font-size:0.70rem;color:#555d78;border-top:1px solid #232736;">Best value per metric highlighted in <span style="color:#4d9de0;">blue</span>. Sub-text shows cross-validation mean ± std. Brier score: lower is better.</div></div>'
st.html(table_html)

section_divider()

# ── ROC CURVES ───────────────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'ROC Curves</div>',
    unsafe_allow_html=True,
)
roc_fig = plot_roc_curves(models, X_test, y_test, height=480)
st.plotly_chart(roc_fig, use_container_width=True)

section_divider()

# ── PRECISION-RECALL CURVES ──────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Precision-Recall Curves</div>',
    unsafe_allow_html=True,
)
pr_fig = plot_pr_curves(models, X_test, y_test, height=480)
st.plotly_chart(pr_fig, use_container_width=True)

section_divider()

# ── CALIBRATION CURVES ───────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Calibration Curves</div>',
    unsafe_allow_html=True,
)
cal_fig = plot_calibration_curves(models, X_test, y_test, height=480)
st.plotly_chart(cal_fig, use_container_width=True)

section_divider()

# ── CONFUSION MATRICES ───────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Confusion Matrices</div>',
    unsafe_allow_html=True,
)
cm_fig = plot_confusion_matrices(models, X_test, y_test, height=340)
st.plotly_chart(cm_fig, use_container_width=True)

section_divider()

# ── SURROGATE FIDELITY TABLE ─────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'Surrogate Decision Tree Fidelity</div>',
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def compute_surrogate_fidelity(_n):
    from explainability.surrogate import train_surrogate, extract_rules, surrogate_stats
    results = {}
    for k, model in models.items():
        try:
            surrogate, fidelity = train_surrogate(model, X_train, max_depth=4)
            pseudo_labels = model.predict(X_train)
            stats = surrogate_stats(surrogate, X_train, y_train, pseudo_labels)
            rules = extract_rules(surrogate, feature_names)
            results[k] = {
                'fidelity': stats['fidelity'],
                'accuracy': stats['accuracy'],
                'depth': stats['max_depth'],
                'n_rules': len(rules),
            }
        except Exception as e:
            results[k] = {'fidelity': None, 'accuracy': None, 'depth': None, 'n_rules': None}
    return results


with st.spinner('Training surrogate models for fidelity comparison...'):
    surrogate_results = compute_surrogate_fidelity(len(X_train))

sur_rows = ''
for k in model_keys:
    sr = surrogate_results.get(k, {})
    fid = sr.get('fidelity')
    acc = sr.get('accuracy')
    dep = sr.get('depth')
    nrl = sr.get('n_rules')
    fid_str = f'{fid:.1%}' if fid is not None else '—'
    acc_str = f'{acc:.1%}' if acc is not None else '—'
    dep_str = str(dep) if dep is not None else '—'
    nrl_str = str(nrl) if nrl is not None else '—'
    fid_color = '#2ecc71' if (fid and fid > 0.90) else '#f39c12' if (fid and fid > 0.75) else '#e74c3c'
    sur_rows += f'<tr><td style="color:#e8eaf0;font-family:DM Mono,monospace;">{MODEL_NAMES.get(k, k)}</td><td class="num" style="color:{fid_color};font-weight:600;">{fid_str}</td><td class="num">{acc_str}</td><td class="num">{dep_str}</td><td class="num">{nrl_str}</td></tr>'

sur_table_html = f'<div style="overflow-x:auto;border:1px solid #232736;border-radius:6px;"><table class="data-table" style="width:100%;"><thead><tr><th>Model</th><th style="text-align:right;">Surrogate Fidelity</th><th style="text-align:right;">Surrogate Accuracy</th><th style="text-align:right;">Tree Depth</th><th style="text-align:right;">N Rules</th></tr></thead><tbody>{sur_rows}</tbody></table><div style="padding:8px 14px;font-family:JetBrains Mono,monospace;font-size:0.70rem;color:#555d78;border-top:1px solid #232736;">All surrogates trained with max_depth=4. Fidelity measures agreement with original model predictions.</div></div>'
st.html(sur_table_html)

section_divider()

# ── XAI CAPABILITY MATRIX ────────────────────────────────────────────────────────

st.markdown(
    '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
    'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
    'XAI Capability Matrix</div>',
    unsafe_allow_html=True,
)

CHECK_SVG = f'<span style="color:#2ecc71;">{icon("check", color="#2ecc71", size=14)}</span>'
CROSS_SVG = f'<span style="color:#e74c3c;">{icon("cross", color="#e74c3c", size=14)}</span>'

XAI_METHODS = [
    'SHAP Global',
    'SHAP Local',
    'LIME',
    'PDP + ICE',
    'Surrogate',
    'Counterfactual',
    'Interaction',
]

XAI_NOTES = {
    'lr': {
        'SHAP Global': ('yes', 'Linear SHAP'),
        'SHAP Local': ('yes', 'Linear'),
        'LIME': ('yes', ''),
        'PDP + ICE': ('yes', ''),
        'Surrogate': ('yes', ''),
        'Counterfactual': ('yes', ''),
        'Interaction': ('no', 'Not supported'),
    },
    'rf': {
        'SHAP Global': ('yes', 'Tree SHAP'),
        'SHAP Local': ('yes', 'Tree'),
        'LIME': ('yes', ''),
        'PDP + ICE': ('yes', ''),
        'Surrogate': ('yes', ''),
        'Counterfactual': ('yes', ''),
        'Interaction': ('yes', 'Tree SHAP'),
    },
    'xgb': {
        'SHAP Global': ('yes', 'Tree SHAP'),
        'SHAP Local': ('yes', 'Tree'),
        'LIME': ('yes', ''),
        'PDP + ICE': ('yes', ''),
        'Surrogate': ('yes', ''),
        'Counterfactual': ('yes', ''),
        'Interaction': ('yes', 'Tree SHAP'),
    },
    'lgbm': {
        'SHAP Global': ('yes', 'Tree SHAP'),
        'SHAP Local': ('yes', 'Tree'),
        'LIME': ('yes', ''),
        'PDP + ICE': ('yes', ''),
        'Surrogate': ('yes', ''),
        'Counterfactual': ('yes', ''),
        'Interaction': ('yes', 'Tree SHAP'),
    },
}

xai_header = '<tr><th>Model</th>' + ''.join(
    f'<th style="text-align:center;white-space:nowrap;">{m}</th>' for m in XAI_METHODS
) + '</tr>'

xai_rows = ''
for k in model_keys:
    caps = XAI_NOTES.get(k, {})
    row = f'<td style="color:#e8eaf0;font-family:DM Mono,monospace;white-space:nowrap;">{MODEL_NAMES.get(k, k)}</td>'
    for m in XAI_METHODS:
        support, note = caps.get(m, ('no', ''))
        icon_html = CHECK_SVG if support == 'yes' else CROSS_SVG
        note_html = f'<div style="font-size:0.65rem;color:#555d78;margin-top:2px;">{note}</div>' if note else ''
        row += f'<td style="text-align:center;">{icon_html}{note_html}</td>'
    xai_rows += f'<tr>{row}</tr>'

st.html(f'<div style="overflow-x:auto;border:1px solid #232736;border-radius:6px;"><table class="data-table" style="width:100%;"><thead>{xai_header}</thead><tbody>{xai_rows}</tbody></table></div>')
