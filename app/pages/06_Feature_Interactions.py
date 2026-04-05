"""
Feature Interactions — CreditXAI Enterprise
SHAP interaction values for XGBoost model showing pairwise feature effects.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st

st.set_page_config(
    page_title="Feature Interactions | CreditXAI",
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
top_nav('06')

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

if 'xgb' not in models:
    warning_panel(
        "XGBoost model not found. SHAP interaction values require the XGBoost model. "
        "Run <code>make train</code> to generate models."
    )
    st.stop()

# ── PAGE HEADER ─────────────────────────────────────────────────────────────────

page_header(
    'interaction',
    'Feature Interactions',
    'SHAP pairwise interaction values quantify how pairs of features jointly influence '
    'the XGBoost model\'s predictions beyond their individual main effects.'
)

# ── INFO PANEL ───────────────────────────────────────────────────────────────────

info_panel(
    '<b>SHAP Interaction Values</b> decompose each prediction into pairwise contributions. '
    'For features i and j, the interaction value measures the additional effect of their combination '
    'beyond their individual SHAP values. A positive interaction means the features amplify each other\'s '
    'effect; a negative interaction means suppression. Computing these values is expensive — '
    'the matrix has O(n_features^2) entries computed over all test samples.'
)

# ── COMPUTE INTERACTIONS ─────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def compute_interactions(_n_rows):
    from explainability.interaction import compute_shap_interactions, compute_mean_interaction_matrix
    xgb_model = models['xgb']
    sv_interaction = compute_shap_interactions(xgb_model, X_test)
    mean_matrix = compute_mean_interaction_matrix(sv_interaction)
    return sv_interaction, mean_matrix


compute_btn = st.button('Compute Interactions (XGBoost)', use_container_width=False)

if 'interactions_computed' not in st.session_state:
    st.session_state['interactions_computed'] = False

if compute_btn:
    st.session_state['interactions_computed'] = True

if st.session_state['interactions_computed']:
    with st.spinner('Computing SHAP interaction values across all test samples — this may take 30-90 seconds...'):
        sv_interaction, mean_matrix = compute_interactions(len(X_test))

    from explainability.interaction import (
        plot_interaction_heatmap,
        get_top_interaction_pairs,
        plot_interaction_dependence,
    )

    section_divider()

    # ── INTERACTION HEATMAP ──────────────────────────────────────────────────────

    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
        'Interaction Heatmap — Top 15 Features</div>',
        unsafe_allow_html=True,
    )

    heatmap_fig = plot_interaction_heatmap(mean_matrix, feature_names, top_n=15, height=620)
    st.plotly_chart(heatmap_fig, use_container_width=True)

    section_divider()

    # ── TOP INTERACTION PAIRS TABLE ──────────────────────────────────────────────

    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
        'Top 10 Interaction Pairs</div>',
        unsafe_allow_html=True,
    )

    top_pairs_df = get_top_interaction_pairs(
        mean_matrix, feature_names, top_n=10, shap_interactions=sv_interaction
    )

    rows_html = ''
    for _, row in top_pairs_df.iterrows():
        direction_color = '#2ecc71' if row['Direction'] == 'Amplifying' else '#e74c3c'
        rows_html += f'<tr><td class="num" style="color:#555d78;">{int(row["Rank"])}</td><td style="color:#4d9de0;">{row["Feature A"]}</td><td style="color:#9b59b6;">{row["Feature B"]}</td><td class="num" style="color:#e8eaf0;">{row["Mean |Interaction|"]:.6f}</td><td style="color:{direction_color};">{row["Direction"]}</td></tr>'

    table_html = '<div style="overflow-x:auto;border:1px solid #232736;border-radius:6px;margin-bottom:16px;"><table class="data-table" style="width:100%;"><thead><tr><th>Rank</th><th>Feature A</th><th>Feature B</th><th style="text-align:right;">Mean |Interaction|</th><th>Direction</th></tr></thead><tbody>' + rows_html + '</tbody></table></div>'
    st.html(table_html)

    section_divider()

    # ── PAIR SELECTOR FOR DEPENDENCE PLOT ────────────────────────────────────────

    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.82rem;color:#555d78;'
        'text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">'
        'Interaction Dependence Plot</div>',
        unsafe_allow_html=True,
    )

    # Build pair options from top pairs
    top_pairs_options = [
        (row['Feature A'], row['Feature B'])
        for _, row in top_pairs_df.iterrows()
    ]
    top_feat_a = [p[0] for p in top_pairs_options]
    top_feat_b = [p[1] for p in top_pairs_options]

    col_a, col_b = st.columns(2)
    with col_a:
        sel_feat_a = st.selectbox(
            'Feature A (x-axis)',
            options=top_feat_a,
            index=0,
            key='interaction_feat_a',
        )
    with col_b:
        # Default Feature B from top pair that includes Feature A
        default_b_opts = [p[1] for p in top_pairs_options if p[0] == sel_feat_a]
        if not default_b_opts:
            default_b_opts = top_feat_b
        sel_feat_b = st.selectbox(
            'Feature B (color axis)',
            options=feature_names,
            index=feature_names.index(default_b_opts[0]) if default_b_opts[0] in feature_names else 0,
            key='interaction_feat_b',
        )

    dependence_fig = plot_interaction_dependence(
        sv_interaction, X_test, sel_feat_a, sel_feat_b, feature_names, height=450
    )
    st.plotly_chart(dependence_fig, use_container_width=True)

    # ── INTERPRETATION PANEL ──────────────────────────────────────────────────────

    # Find the direction for this pair
    pair_row = top_pairs_df[
        (top_pairs_df['Feature A'] == sel_feat_a) & (top_pairs_df['Feature B'] == sel_feat_b)
    ]
    if not pair_row.empty:
        direction = pair_row.iloc[0]['Direction']
    else:
        # Try reverse
        pair_row_rev = top_pairs_df[
            (top_pairs_df['Feature A'] == sel_feat_b) & (top_pairs_df['Feature B'] == sel_feat_a)
        ]
        direction = pair_row_rev.iloc[0]['Direction'] if not pair_row_rev.empty else 'Amplifying'

    if direction == 'Amplifying':
        interp_text = (
            f'When <b style="color:#9b59b6;">{sel_feat_b}</b> is high, '
            f'<b style="color:#4d9de0;">{sel_feat_a}</b>\'s effect on default risk is '
            f'<b style="color:#e74c3c;">amplified</b> — the two features reinforce each other\'s contribution.'
        )
    else:
        interp_text = (
            f'When <b style="color:#9b59b6;">{sel_feat_b}</b> is high, '
            f'<b style="color:#4d9de0;">{sel_feat_a}</b>\'s effect on default risk is '
            f'<b style="color:#2ecc71;">suppressed</b> — the two features partially cancel each other\'s contribution.'
        )

    info_panel(interp_text)

else:
    # ── INITIAL STATE ─────────────────────────────────────────────────────────────
    st.markdown('''
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:24px;">
        <div class="card card-accent">
            <div class="card-title">Pairwise Interactions</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                SHAP interaction values decompose each prediction into contributions
                from all feature pairs — revealing synergistic and suppressive effects.
            </div>
        </div>
        <div class="card card-accent">
            <div class="card-title">Heatmap</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                A symmetric matrix showing the mean absolute interaction between every
                pair of the top 15 most interactive features.
            </div>
        </div>
        <div class="card card-accent">
            <div class="card-title">Dependence Plot</div>
            <div style="color:#8a90a8;font-size:0.82rem;line-height:1.6;">
                Scatter chart showing how Feature A's interaction with Feature B varies
                across its value range, colored by Feature B's value.
            </div>
        </div>
    </div>

    <div class="warning-panel" style="margin-top:24px;">
        <b>Performance Note:</b> SHAP interaction computation is O(n_samples x n_features^2).
        For large datasets this may take 1-3 minutes. Results are cached after the first computation.
    </div>
    ''', unsafe_allow_html=True)
