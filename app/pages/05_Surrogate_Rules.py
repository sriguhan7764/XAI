"""
Surrogate Decision Rules — CreditXAI Enterprise
Decision tree surrogate models that mimic black-box predictions with human-readable rules.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

st.set_page_config(
    page_title="Surrogate Rules | CreditXAI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

from components.layout import (
    inject_css, page_header, metric_card, badge,
    sidebar_logo, info_panel, warning_panel, section_divider, icon, ICONS,
    top_nav
)
from components.charts import MODEL_NAMES, MODEL_COLORS

inject_css()
sidebar_logo()
top_nav('05')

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
    'tree',
    'Surrogate Decision Rules',
    'Train an interpretable decision tree to mimic black-box model predictions. '
    'Extract human-readable if-then rules and trace individual instance decision paths.'
)

# ── CONTROLS ─────────────────────────────────────────────────────────────────────
_s1, _s2, _s3 = st.columns([3, 2, 2])

model_label_map = {'Logistic Reg.': 'lr', 'Random Forest': 'rf', 'XGBoost': 'xgb', 'LightGBM': 'lgbm'}
available_labels = [lbl for lbl, k in model_label_map.items() if k in models]

with _s1:
    selected_label = st.radio('Target Model', available_labels, index=0, horizontal=True)
model_key = model_label_map[selected_label]
selected_model = models[model_key]

with _s2:
    max_depth = st.slider('Max Tree Depth', min_value=3, max_value=5, value=4, step=1)
with _s3:
    train_btn = st.button('Train Surrogate', use_container_width=True, type='primary')

# ── SURROGATE TRAINING ──────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def train_and_extract(_model_key, _max_depth, _X_train_hash):
    from explainability.surrogate import train_surrogate, extract_rules, surrogate_stats
    model = models[_model_key]
    surrogate, fidelity = train_surrogate(model, X_train, max_depth=_max_depth)
    pseudo_labels = model.predict(X_train)
    stats = surrogate_stats(surrogate, X_train, y_train, pseudo_labels)
    rules = extract_rules(surrogate, feature_names)
    return surrogate, fidelity, stats, rules


# Use session state to persist surrogate between reruns
if 'surrogate_key' not in st.session_state:
    st.session_state['surrogate_key'] = None
if 'surrogate_depth' not in st.session_state:
    st.session_state['surrogate_depth'] = None
if 'surrogate_trained' not in st.session_state:
    st.session_state['surrogate_trained'] = False

if train_btn:
    st.session_state['surrogate_key'] = model_key
    st.session_state['surrogate_depth'] = max_depth
    st.session_state['surrogate_trained'] = True

# Auto-train if session has cached params
if st.session_state['surrogate_trained']:
    _key = st.session_state['surrogate_key']
    _depth = st.session_state['surrogate_depth']
else:
    _key = None
    _depth = None

if _key and _key in models:
    with st.spinner('Training surrogate decision tree...'):
        X_train_hash = len(X_train)
        surrogate_tree, fidelity, stats, rules = train_and_extract(
            _key, _depth, X_train_hash
        )

    # ── METRICS ROW ──────────────────────────────────────────────────────────────

    section_divider()
    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:14px;">'
        'Surrogate Performance Metrics</div>',
        unsafe_allow_html=True,
    )

    fidelity_pct = stats['fidelity'] * 100
    acc_pct = stats['accuracy'] * 100
    fidelity_class = 'success' if fidelity_pct > 90 else ('warning' if fidelity_pct > 75 else 'danger')

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card(f"{fidelity_pct:.1f}%", "Fidelity Score", color_class=fidelity_class)
    with c2:
        metric_card(f"{acc_pct:.1f}%", "Surrogate Accuracy")
    with c3:
        metric_card(str(stats['n_leaves']), "Leaf Nodes")
    with c4:
        metric_card(str(stats['n_nodes']), "Total Nodes")
    with c5:
        metric_card(str(stats['max_depth']), "Tree Depth")

    section_divider()

    # ── RULE TABLE ───────────────────────────────────────────────────────────────

    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
        'Extracted Decision Rules</div>',
        unsafe_allow_html=True,
    )

    # Sort rules by confidence descending (already sorted by extract_rules)
    rules_sorted = sorted(rules, key=lambda r: r['confidence'], reverse=True)

    rows_html = ''
    for i, rule in enumerate(rules_sorted[:25]):
        conf = rule.get('confidence', 0)
        cov = rule.get('coverage', 0)
        depth = rule.get('depth', 0)
        pred = rule.get('prediction', 0)
        conds = rule.get('conditions', [])
        pred_label = 'Good Risk' if pred == 0 else 'Bad Risk'
        pred_color = '#2ecc71' if pred == 0 else '#e74c3c'
        conf_color = '#2ecc71' if conf >= 0.90 else '#f39c12' if conf >= 0.75 else '#8a90a8'
        bg_color = 'rgba(46,204,113,0.06)' if pred == 0 else 'rgba(231,76,60,0.06)'
        cond_html = '<br>'.join(conds)
        rows_html += f'<tr style="background:{bg_color};"><td class="num" style="color:#555d78;">{i+1}</td><td style="font-size:0.75rem;line-height:1.6;color:#8a90a8;">{cond_html}</td><td style="color:{pred_color};font-weight:600;">{pred_label}</td><td class="num" style="color:{conf_color};">{conf:.1%}</td><td class="num">{cov:.2%}</td><td class="num">{depth}</td></tr>'

    table_html = '<div style="overflow-x:auto;border:1px solid #232736;border-radius:6px;margin-bottom:16px;"><table class="data-table" style="width:100%;"><thead><tr><th style="text-align:right;">#</th><th>Conditions</th><th>Prediction</th><th style="text-align:right;">Confidence</th><th style="text-align:right;">Coverage</th><th style="text-align:right;">Depth</th></tr></thead><tbody>' + rows_html + '</tbody></table></div>'
    st.html(table_html)

    section_divider()

    # ── INSTANCE RULE PATH ───────────────────────────────────────────────────────

    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
        'Instance Decision Path</div>',
        unsafe_allow_html=True,
    )

    n_instances = len(X_test)
    instance_idx = st.slider(
        'Select Instance',
        min_value=0,
        max_value=n_instances - 1,
        value=0,
        step=1,
        key='surrogate_instance_slider',
    )

    X_instance = X_test.iloc[[instance_idx]]

    from explainability.surrogate import get_instance_rule_path

    path_steps = get_instance_rule_path(surrogate_tree, X_instance, feature_names)
    true_label = int(y_test.iloc[instance_idx])
    pred_label = int(surrogate_tree.predict(X_instance)[0])

    label_str = ['Good Risk', 'Bad Risk']

    info_panel(
        f'Instance <b>#{instance_idx}</b> — '
        f'True Label: <b style="color:{"#2ecc71" if true_label==0 else "#e74c3c"};">{label_str[true_label]}</b> | '
        f'Surrogate Prediction: <b style="color:{"#2ecc71" if pred_label==0 else "#e74c3c"};">{label_str[pred_label]}</b>'
    )

    path_html = ''
    for step_num, step in enumerate(path_steps):
        if step['type'] == 'split':
            border_color = '#2e4a7a'
            bg_color = '#1a1d26'
            step_label = f'Split Node {step["node_id"]}'
            detail = step['decision']
            samples_info = f'Samples at node: {step["samples"]}'
            path_html += f'<div class="rule-step" style="border-left-color:{border_color};background:{bg_color};margin-bottom:6px;"><span class="rule-step-num">{step_num + 1}</span><div><div style="color:#4d9de0;font-size:0.72rem;font-family:DM Mono,monospace;margin-bottom:3px;">{step_label}</div><div style="color:#e8eaf0;font-size:0.80rem;">{detail}</div><div style="color:#555d78;font-size:0.70rem;margin-top:2px;">{samples_info}</div></div></div>'
        else:
            # Leaf node
            is_good_leaf = step['class'] == 'Good Risk'
            border_color = '#2ecc71' if is_good_leaf else '#e74c3c'
            bg_color = '#0d3a20' if is_good_leaf else '#3a0d0d'
            leaf_class = '' if is_good_leaf else 'bad'
            conf_pct = f"{step['confidence']:.1%}"
            path_html += f'<div class="rule-step leaf {leaf_class}" style="border-left-color:{border_color};background:{bg_color};margin-bottom:6px;"><span class="rule-step-num">{step_num + 1}</span><div><div style="color:{border_color};font-size:0.72rem;font-family:DM Mono,monospace;margin-bottom:3px;">Leaf Node {step["node_id"]}</div><div style="color:#e8eaf0;font-size:0.80rem;">{step["decision"]}</div><div style="color:#8a90a8;font-size:0.70rem;margin-top:2px;">Confidence: <span style="color:{border_color};">{conf_pct}</span> | Samples: {step["samples"]}</div></div></div>'

    st.html(path_html)

    section_divider()

    # ── TREE STRUCTURE SUNBURST ──────────────────────────────────────────────────

    st.html('<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">Tree Structure Visualization</div>')

    info_panel(
        'Sunburst chart showing the full surrogate tree structure. '
        'Each segment represents a node. Segment size is proportional to the number of training samples '
        'that pass through that node. Blue = split nodes, Green = Good Risk leaves, Red = Bad Risk leaves.'
    )

    from explainability.surrogate import build_tree_sunburst
    sunburst_fig = build_tree_sunburst(surrogate_tree, feature_names)
    st.plotly_chart(sunburst_fig, use_container_width=True)

else:
    # ── INITIAL STATE ────────────────────────────────────────────────────────────
    info_panel(
        'Select a target model and maximum tree depth in the sidebar, '
        'then click <b>Train Surrogate</b> to train an interpretable decision tree '
        'that mimics the selected model\'s predictions.'
    )

    st.markdown('''
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:24px;">
        <div class="card card-accent">
            <div class="card-title">Fidelity</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                Measures how well the surrogate replicates the original model's predictions.
                Target fidelity above 90% for reliable rule extraction.
            </div>
        </div>
        <div class="card card-accent">
            <div class="card-title">Rule Extraction</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                Each path from root to leaf becomes a human-readable if-then rule,
                with confidence and support statistics.
            </div>
        </div>
        <div class="card card-accent">
            <div class="card-title">Instance Path</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                Trace exactly which decision nodes any specific instance traverses
                from root to its predicted leaf node.
            </div>
        </div>
    </div>
    ''', unsafe_allow_html=True)
