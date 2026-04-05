"""
CreditXAI Enterprise — Global Explainability
Feature importance, SHAP summary, PDP + ICE, and SHAP dependence plots.
"""
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(
    page_title="Global Explainability — CreditXAI",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='7' stroke='%234d9de0' stroke-width='1.5' fill='none'/><circle cx='8' cy='8' r='3' fill='%234d9de0'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from components.layout import (
    inject_css, sidebar_logo, page_header, metric_card,
    icon, info_panel, warning_panel, section_divider, badge, ICONS,
    top_nav
)

inject_css()
sidebar_logo()
top_nav('02')

import numpy as np
import pandas as pd
import json
import joblib

from explainability.global_xai import (
    get_feature_importance, plot_feature_importance,
    plot_feature_ranking_comparison, plot_shap_beeswarm,
    plot_shap_mean_bar, plot_pdp_ice, plot_shap_dependence
)

# ── PATHS ───────────────────────────────────────────────────────────────────
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
MODELS_DIR = os.path.join(ROOT, 'models')
PROCESSED_DIR = os.path.join(ROOT, 'data', 'processed')

MODEL_KEY_MAP = {'LR': 'lr', 'RF': 'rf', 'XGBoost': 'xgb', 'LightGBM': 'lgbm'}
MODEL_FULL_NAMES = {
    'lr': 'Logistic Regression',
    'rf': 'Random Forest',
    'xgb': 'XGBoost',
    'lgbm': 'LightGBM',
}


# ── CACHED LOADERS ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_all_models():
    models = {}
    for k in ['lr', 'rf', 'xgb', 'lgbm']:
        p = os.path.join(MODELS_DIR, f'{k}_model.pkl')
        if os.path.exists(p):
            models[k] = joblib.load(p)
    return models


@st.cache_data(show_spinner=False)
def load_shap_values(model_key):
    sv_path = os.path.join(MODELS_DIR, 'shap_values', f'{model_key}_shap.npy')
    ev_path = os.path.join(MODELS_DIR, 'shap_values', f'{model_key}_expected.npy')
    if os.path.exists(sv_path) and os.path.exists(ev_path):
        sv = np.load(sv_path)
        ev = float(np.load(ev_path)[0])
        return sv, ev
    return None, None


@st.cache_data(show_spinner=False)
def load_test_data():
    xp = os.path.join(PROCESSED_DIR, 'X_test.parquet')
    yp = os.path.join(PROCESSED_DIR, 'y_test.parquet')
    if os.path.exists(xp) and os.path.exists(yp):
        X = pd.read_parquet(xp)
        y = pd.read_parquet(yp).iloc[:, 0]
        return X, y
    return None, None


@st.cache_data(show_spinner=False)
def load_train_data():
    xp = os.path.join(PROCESSED_DIR, 'X_train.parquet')
    yp = os.path.join(PROCESSED_DIR, 'y_train.parquet')
    if os.path.exists(xp) and os.path.exists(yp):
        X = pd.read_parquet(xp)
        y = pd.read_parquet(yp).iloc[:, 0]
        return X, y
    return None, None


@st.cache_data(show_spinner=False)
def load_feature_names():
    fp = os.path.join(PROCESSED_DIR, 'feature_names.json')
    if os.path.exists(fp):
        with open(fp) as f:
            return json.load(f)
    return None


# ── LOAD ─────────────────────────────────────────────────────────────────────
with st.spinner("Loading artifacts..."):
    all_models = load_all_models()
    X_test, y_test = load_test_data()
    X_train, y_train = load_train_data()
    feature_names = load_feature_names()

if not all_models:
    warning_panel(
        "No trained models found. Run <code>python src/model_training.py</code> "
        "from the project root."
    )
    st.stop()

if feature_names is None or X_test is None:
    warning_panel("Feature names or test data missing. Run the preprocessing and training pipeline first.")
    st.stop()

page_header("magnify", "Global Explainability",
            "Model-level feature importance, SHAP summary plots, PDP+ICE, and SHAP dependence analysis.")

# ── MODEL SELECTOR ───────────────────────────────────────────────────────────
st.markdown('''
<div style="font-family: DM Mono, monospace; font-size: 0.75rem; color: var(--text-tertiary);
            text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 10px;">
    Select Model
</div>
''', unsafe_allow_html=True)

model_choice = st.radio(
    "Model", list(MODEL_KEY_MAP.keys()),
    horizontal=True, label_visibility="collapsed"
)
model_key = MODEL_KEY_MAP[model_choice]
model = all_models.get(model_key)
model_full_name = MODEL_FULL_NAMES[model_key]

if model is None:
    warning_panel(f"Model '{model_full_name}' not found in saved artifacts.")
    st.stop()

shap_values, expected_val = load_shap_values(model_key)

section_divider()

# ── TABS ─────────────────────────────────────────────────────────────────────
tab_fi, tab_shap, tab_pdp, tab_dep = st.tabs([
    "  FEATURE IMPORTANCE  ",
    "  SHAP SUMMARY  ",
    "  PDP + ICE  ",
    "  SHAP DEPENDENCE  ",
])

# ── TAB 1: FEATURE IMPORTANCE ────────────────────────────────────────────────
with tab_fi:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    imp_df = get_feature_importance(model, feature_names, model_key)
    fig_fi = plot_feature_importance(imp_df, model_full_name, top_n=15, height=500)
    st.plotly_chart(fig_fi, use_container_width=True)

    section_divider()

    st.markdown(f'''
    <div class="card-title">
        {icon("compare", color="#4d9de0", size=14)} &nbsp; Cross-Model Feature Ranking Comparison
    </div>
    ''', unsafe_allow_html=True)

    try:
        ranking_df = plot_feature_ranking_comparison(all_models, feature_names)
        # Render as HTML table
        cols_to_show = ['Feature', 'Consensus Rank', 'Consensus (Borda)'] + \
                       [k.upper() for k in all_models.keys()]
        cols_available = [c for c in cols_to_show if c in ranking_df.columns]

        rows_html = ''
        for _, row in ranking_df[cols_available].iterrows():
            cells = ''
            for col_name in cols_available:
                val = row[col_name]
                if col_name == 'Feature':
                    cells += f'<td>{val}</td>'
                elif col_name == 'Consensus Rank':
                    cells += f'<td class="num" style="color:var(--accent)">{val}</td>'
                else:
                    cells += f'<td class="num">{val}</td>'
            rows_html += f'<tr>{cells}</tr>'

        header_html = ''.join(f'<th>{c}</th>' for c in cols_available)
        st.html(f'<div style="overflow-x:auto;"><table class="data-table"><thead><tr>{header_html}</tr></thead><tbody>{rows_html}</tbody></table></div>')
    except Exception as e:
        warning_panel(f"Feature ranking comparison failed: {e}")

    info_panel(
        "Borda count aggregates rankings across all models. "
        "A lower model rank (e.g., rank 1) and higher Borda score indicates "
        "consistent importance across different model families."
    )

# ── TAB 2: SHAP SUMMARY ──────────────────────────────────────────────────────
with tab_shap:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    if shap_values is None:
        warning_panel("Pre-computed SHAP values not found. Ensure model training completed successfully.")
    else:
        col_bee, col_bar = st.columns([6, 4])

        with col_bee:
            st.markdown(f'''
            <div class="card-title">
                {icon("magnify", color="#4d9de0", size=14)} &nbsp; SHAP Beeswarm — {model_full_name}
            </div>
            ''', unsafe_allow_html=True)
            try:
                fig_bee = plot_shap_beeswarm(shap_values, X_test, feature_names,
                                              model_full_name, top_n=15)
                st.plotly_chart(fig_bee, use_container_width=True)
            except Exception as e:
                warning_panel(f"Beeswarm plot failed: {e}")

        with col_bar:
            st.markdown(f'''
            <div class="card-title">
                {icon("chart_bar", color="#4d9de0", size=14)} &nbsp; Mean |SHAP| — {model_full_name}
            </div>
            ''', unsafe_allow_html=True)
            try:
                fig_bar = plot_shap_mean_bar(shap_values, feature_names,
                                              model_full_name, top_n=15)
                st.plotly_chart(fig_bar, use_container_width=True)
            except Exception as e:
                warning_panel(f"Mean SHAP bar plot failed: {e}")

        info_panel(
            "SHAP (SHapley Additive exPlanations) values measure each feature's average contribution "
            "to model predictions across all test instances. "
            "Red dots in the beeswarm indicate high feature values; blue indicates low. "
            "Positive SHAP = pushes prediction toward Bad Risk; negative = toward Good Risk."
        )

# ── TAB 3: PDP + ICE ─────────────────────────────────────────────────────────
with tab_pdp:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    if X_train is None:
        warning_panel("Training data not found. Ensure data/processed/X_train.parquet exists.")
    else:
        numeric_features = [f for f in feature_names if X_train[f].nunique() > 5]
        selected_feature = st.selectbox(
            "Select Feature for PDP + ICE",
            numeric_features,
            index=numeric_features.index('credit_amount') if 'credit_amount' in numeric_features else 0
        )

        try:
            with st.spinner("Computing PDP + ICE (this may take a moment)..."):
                fig_pdp = plot_pdp_ice(
                    model, X_train, selected_feature, feature_names,
                    n_ice=60, height=450
                )
            st.plotly_chart(fig_pdp, use_container_width=True)

            st.markdown(f'''
            <div class="card card-accent" style="margin-top: 8px;">
                <div class="card-title">
                    {icon("magnify", color="#4d9de0", size=13)} &nbsp;
                    Interpretation Guide
                </div>
                <div style="font-family: Syne, sans-serif; font-size: 0.82rem;
                            color: var(--text-secondary); line-height: 1.6;">
                    <strong style="color: var(--accent);">PDP (blue line):</strong>
                    Average predicted probability of default as <em>{selected_feature}</em> varies,
                    holding all other features at their observed values.<br><br>
                    <strong style="color: rgba(77,157,224,0.5);">ICE lines (faint):</strong>
                    Individual conditional expectation — each line shows one applicant's
                    predicted risk as <em>{selected_feature}</em> changes.
                    Heterogeneous ICE lines suggest interaction effects.
                </div>
            </div>
            ''', unsafe_allow_html=True)
        except Exception as e:
            warning_panel(f"PDP + ICE computation failed: {e}. Some models may not support sklearn's partial_dependence.")

# ── TAB 4: SHAP DEPENDENCE ──────────────────────────────────────────────────
with tab_dep:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    if shap_values is None:
        warning_panel("Pre-computed SHAP values not found.")
    else:
        dep_col1, dep_col2 = st.columns(2)
        with dep_col1:
            main_feature = st.selectbox(
                "Main Feature (x-axis / SHAP y-axis)",
                feature_names,
                index=feature_names.index('credit_amount') if 'credit_amount' in feature_names else 0,
                key="dep_main"
            )
        with dep_col2:
            interaction_feature = st.selectbox(
                "Interaction Feature (color)",
                feature_names,
                index=feature_names.index('duration') if 'duration' in feature_names else 1,
                key="dep_interact"
            )

        try:
            fig_dep = plot_shap_dependence(
                shap_values, X_test, main_feature, interaction_feature, feature_names
            )
            st.plotly_chart(fig_dep, use_container_width=True)

            st.markdown(f'''
            <div class="card card-accent" style="margin-top: 8px;">
                <div class="card-title">
                    {icon("interaction", color="#4d9de0", size=13)} &nbsp; Interpretation Note
                </div>
                <div style="font-family: Syne, sans-serif; font-size: 0.82rem;
                            color: var(--text-secondary); line-height: 1.6;">
                    Each point is one test applicant.
                    The x-axis shows the raw value of <em>{main_feature}</em>;
                    the y-axis shows its SHAP contribution to default probability.
                    Color encodes <em>{interaction_feature}</em> —
                    a color gradient pattern within a region suggests an interaction effect
                    between these two features.
                </div>
            </div>
            ''', unsafe_allow_html=True)
        except Exception as e:
            warning_panel(f"SHAP dependence plot failed: {e}")
