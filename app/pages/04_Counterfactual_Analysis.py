"""
CreditXAI Enterprise — Counterfactual Analysis
Counterfactual generation, what-if simulator, action summary, feasibility filtering.
"""
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(
    page_title="Counterfactual Analysis — CreditXAI",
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
top_nav('04')

import numpy as np
import pandas as pd
import json
import joblib

from explainability.counterfactual import (
    generate_counterfactuals_manual, format_cf_comparison,
    get_actionable_suggestions
)
from explainability.local_xai import shap_waterfall_plotly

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
IMMUTABLE_ALWAYS = ['age', 'sex_male', 'sex_female']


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
def load_all_shap_values():
    all_sv, all_ev = {}, {}
    for k in ['lr', 'rf', 'xgb', 'lgbm']:
        sv_path = os.path.join(MODELS_DIR, 'shap_values', f'{k}_shap.npy')
        ev_path = os.path.join(MODELS_DIR, 'shap_values', f'{k}_expected.npy')
        if os.path.exists(sv_path) and os.path.exists(ev_path):
            all_sv[k] = np.load(sv_path)
            all_ev[k] = float(np.load(ev_path)[0])
    return all_sv, all_ev


@st.cache_data(show_spinner=False)
def load_test_data():
    xp = os.path.join(PROCESSED_DIR, 'X_test.parquet')
    yp = os.path.join(PROCESSED_DIR, 'y_test.parquet')
    if os.path.exists(xp) and os.path.exists(yp):
        return pd.read_parquet(xp), pd.read_parquet(yp).iloc[:, 0]
    return None, None


@st.cache_data(show_spinner=False)
def load_train_data():
    xp = os.path.join(PROCESSED_DIR, 'X_train.parquet')
    yp = os.path.join(PROCESSED_DIR, 'y_train.parquet')
    if os.path.exists(xp) and os.path.exists(yp):
        return pd.read_parquet(xp), pd.read_parquet(yp).iloc[:, 0]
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
    all_shap_values, all_expected_vals = load_all_shap_values()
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
    warning_panel("Feature names or test data missing.")
    st.stop()

page_header("branch", "Counterfactual Analysis",
            "Generate alternative scenarios that change the credit decision, with feasibility filtering and what-if simulation.")

# ── CONTROLS ─────────────────────────────────────────────────────────────────
_c1, _c2, _c3, _c4 = st.columns([3, 2, 2, 1])
with _c1:
    n_test = len(X_test)
    instance_idx = st.slider("Test Instance", 0, n_test - 1, 0)
with _c2:
    model_choice = st.radio("Model", list(MODEL_KEY_MAP.keys()), horizontal=True)
with _c3:
    n_cf = st.selectbox("Number of Counterfactuals", [2, 3, 4, 5], index=1)
with _c4:
    feasibility_filter = st.checkbox("Exclude age/sex", value=True)

model_key = MODEL_KEY_MAP[model_choice]
model = all_models.get(model_key)
model_full_name = MODEL_FULL_NAMES[model_key]

if model is None:
    warning_panel(f"Model '{model_full_name}' not loaded.")
    st.stop()

# ── CURRENT PREDICTION ────────────────────────────────────────────────────────
instance = X_test.iloc[instance_idx]
instance_df = pd.DataFrame([instance.values], columns=feature_names)
actual_label = int(y_test.iloc[instance_idx])
proba = model.predict_proba(instance_df)[0]
pred_class = int(proba[1] >= 0.5)
prob_bad = proba[1]
prob_good = proba[0]

col_inst, col_actual, col_pred, col_pb = st.columns(4)
with col_inst:
    metric_card(f"#{instance_idx}", "Test Instance", "")
with col_actual:
    metric_card("Bad Risk" if actual_label == 1 else "Good Risk", "Actual",
                "danger" if actual_label == 1 else "success")
with col_pred:
    metric_card("Bad Risk" if pred_class == 1 else "Good Risk", "Prediction",
                "danger" if pred_class == 1 else "success")
with col_pb:
    metric_card(f"{prob_bad*100:.1f}%", "P(Default)", "danger" if prob_bad >= 0.5 else "success")

section_divider()

# ── SHAP for this instance ────────────────────────────────────────────────────
shap_vals_instance = None
expected_val = 0.5
if model_key in all_shap_values:
    sv_matrix = all_shap_values[model_key]
    if instance_idx < len(sv_matrix):
        shap_vals_instance = sv_matrix[instance_idx]
        expected_val = all_expected_vals.get(model_key, 0.5)

# ── GENERATE COUNTERFACTUALS BUTTON ──────────────────────────────────────────
cf_btn_col, _ = st.columns([2, 6])
with cf_btn_col:
    gen_btn = st.button("Generate Counterfactuals", use_container_width=True)

if gen_btn:
    if X_train is None:
        warning_panel("Training data required for counterfactual generation.")
    else:
        with st.spinner("Generating counterfactuals..."):
            immutable = IMMUTABLE_ALWAYS if feasibility_filter else []
            cf_list = generate_counterfactuals_manual(
                model, instance_df, X_train, feature_names,
                n_cf=n_cf,
                immutable_features=immutable,
                n_candidates=3000,
            )
        st.session_state['cf_list'] = cf_list
        st.session_state['cf_instance_idx'] = instance_idx
        st.session_state['cf_model_key'] = model_key

# ── SHOW COUNTERFACTUALS ──────────────────────────────────────────────────────
cf_list = st.session_state.get('cf_list', None)
cf_context_match = (
    st.session_state.get('cf_instance_idx') == instance_idx and
    st.session_state.get('cf_model_key') == model_key
)

if cf_list is not None and cf_context_match:
    st.markdown(f'''
    <div class="card-title">
        {icon("compare", color="#4d9de0", size=14)} &nbsp;
        Counterfactual Comparison — {len(cf_list)} scenarios found
    </div>
    ''', unsafe_allow_html=True)

    if len(cf_list) == 0:
        warning_panel(
            "No valid counterfactuals found with the current constraints. "
            "Try reducing feasibility filters or generating more candidates."
        )
    else:
        # Build comparison table
        cf_df = format_cf_comparison(instance_df, cf_list, feature_names)

        # Only show rows where at least one CF changed
        changed_mask = cf_df[[c for c in cf_df.columns if c.endswith('_changed')]].any(axis=1)
        cf_display = cf_df[changed_mask].copy()

        # Build CF column headers
        cf_cols = [c for c in cf_df.columns if c.startswith('CF') and not c.endswith('_changed')]
        cf_probas = []
        for cf_info in cf_list:
            p = model.predict_proba(cf_info['df'])[0, 1]
            cf_probas.append(p)

        header_html = '<th>Feature</th><th>Original</th>'
        for i, p in enumerate(cf_probas):
            outcome = "Approved" if p < 0.5 else "Rejected"
            color = "var(--success)" if p < 0.5 else "var(--danger)"
            header_html += (
                f'<th style="color:{color};">CF {i+1}<br>'
                f'<span style="font-size:0.68rem; font-weight:400;">'
                f'P(bad)={p*100:.1f}% — {outcome}</span></th>'
            )

        rows_html = ''
        for _, row in cf_display.iterrows():
            feat = row['Feature']
            orig = row['Original']
            cells = f'<td>{feat.replace("_", " ")}</td><td class="num">{orig:.4f}</td>'
            for i, col_name in enumerate(cf_cols):
                cf_val = row[col_name]
                changed = row.get(f'{col_name}_changed', False)
                highlight = (
                    'background: var(--warning-dim); color: var(--warning) !important;'
                    if changed else ''
                )
                cells += f'<td class="num" style="{highlight}">{cf_val:.4f}</td>'
            rows_html += f'<tr>{cells}</tr>'

        st.markdown(f'''
        <div style="overflow-x: auto; margin-bottom: 16px;">
            <table class="data-table">
                <thead><tr>{header_html}</tr></thead>
                <tbody>{rows_html}</tbody>
            </table>
        </div>
        <div style="font-family: Syne, sans-serif; font-size: 0.75rem; color: var(--text-tertiary);
                    margin-bottom: 12px;">
            Highlighted cells indicate features that differ from the original.
        </div>
        ''', unsafe_allow_html=True)

        # ── ACTION SUMMARY: CF with fewest changes ────────────────────────────
        best_cf = min(cf_list, key=lambda x: x['n_changes'])
        best_cf_df = best_cf['df']
        best_proba = model.predict_proba(best_cf_df)[0, 1]

        changed_features = []
        for feat in feature_names:
            orig_val = instance_df[feat].values[0]
            cf_val = best_cf_df[feat].values[0]
            if abs(cf_val - orig_val) > 1e-6:
                delta = cf_val - orig_val
                changed_features.append((feat, orig_val, cf_val, delta))

        st.markdown(f'''
        <div class="card card-success" style="margin-top: 8px;">
            <div class="card-title">
                {icon("check", color="#2ecc71", size=14)} &nbsp;
                Recommended Action Plan ({len(changed_features)} change(s) required)
            </div>
            <div style="font-family: Syne, sans-serif; font-size: 0.82rem;
                        color: var(--text-secondary); margin-bottom: 12px;">
                Minimum-change counterfactual reduces P(Default) from
                <strong style="color:var(--danger);">{prob_bad*100:.1f}%</strong>
                to
                <strong style="color:var(--success);">{best_proba*100:.1f}%</strong>
            </div>
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Feature</th>
                        <th>Current Value</th>
                        <th>Target Value</th>
                        <th>Change</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(
                        f'<tr>'
                        f'<td>{feat.replace("_", " ")}</td>'
                        f'<td class="num">{orig:.4f}</td>'
                        f'<td class="num" style="color:var(--success);">{cf:.4f}</td>'
                        f'<td class="num {"bad" if delta > 0 else "good"}">'
                        f'{"+" if delta > 0 else ""}{delta:.4f}</td>'
                        f'</tr>'
                        for feat, orig, cf, delta in changed_features
                    )}
                </tbody>
            </table>
        </div>
        ''', unsafe_allow_html=True)

section_divider()

# ── WHAT-IF SIMULATOR ──────────────────────────────────────────────────────────
st.markdown(f'''
<div class="card-title">
    {icon("interaction", color="#4d9de0", size=14)} &nbsp; What-If Simulator
</div>
<div style="font-family: Syne, sans-serif; font-size: 0.82rem; color: var(--text-secondary);
            margin-bottom: 16px;">
    Adjust feature values interactively to see live risk score updates.
    Top 5 features by SHAP magnitude are shown.
</div>
''', unsafe_allow_html=True)

# Determine top 5 features by |SHAP|
if shap_vals_instance is not None:
    top5_idx = np.argsort(np.abs(shap_vals_instance))[::-1][:5]
    top5_features = [feature_names[i] for i in top5_idx]
else:
    # Fallback: use variance-based selection from training data
    if X_train is not None:
        var_order = X_train.var().sort_values(ascending=False).index.tolist()
        top5_features = [f for f in var_order if f in feature_names][:5]
    else:
        top5_features = feature_names[:5]

# Initialize session state for what-if sliders
if 'whatif_values' not in st.session_state or \
   st.session_state.get('whatif_instance') != instance_idx:
    st.session_state['whatif_values'] = {
        feat: float(instance[feat]) for feat in top5_features
    }
    st.session_state['whatif_instance'] = instance_idx

whatif_cols = st.columns(min(5, len(top5_features)))
for i, feat in enumerate(top5_features):
    with whatif_cols[i]:
        if X_train is not None:
            feat_min = float(X_train[feat].min())
            feat_max = float(X_train[feat].max())
        else:
            feat_min = float(instance[feat]) - 3.0
            feat_max = float(instance[feat]) + 3.0

        step_val = max(0.01, (feat_max - feat_min) / 100)
        current_val = st.session_state['whatif_values'].get(feat, float(instance[feat]))
        current_val = max(feat_min, min(feat_max, current_val))

        new_val = st.slider(
            feat.replace('_', ' '),
            min_value=feat_min,
            max_value=feat_max,
            value=current_val,
            step=step_val,
            key=f"whatif_{feat}_{instance_idx}",
        )
        st.session_state['whatif_values'][feat] = new_val

# Build what-if instance
whatif_instance = instance.copy()
for feat in top5_features:
    whatif_instance[feat] = st.session_state['whatif_values'][feat]

whatif_df = pd.DataFrame([whatif_instance.values], columns=feature_names)
whatif_proba = model.predict_proba(whatif_df)[0]
whatif_prob_bad = whatif_proba[1]
whatif_pred = int(whatif_prob_bad >= 0.5)

delta_prob = whatif_prob_bad - prob_bad

# Live result row
wi_col1, wi_col2, wi_col3, wi_col4 = st.columns(4)
with wi_col1:
    metric_card(f"{prob_bad*100:.1f}%", "Original P(Default)", "")
with wi_col2:
    metric_card(
        f"{whatif_prob_bad*100:.1f}%",
        "What-If P(Default)",
        "danger" if whatif_prob_bad >= 0.5 else "success"
    )
with wi_col3:
    delta_cls = "danger" if delta_prob > 0 else "success"
    metric_card(
        f"{'+'if delta_prob > 0 else ''}{delta_prob*100:.1f}%",
        "Risk Change",
        delta_cls
    )
with wi_col4:
    outcome = "High Default Risk" if whatif_pred == 1 else "Credit Approved"
    metric_card(outcome, "What-If Outcome", "danger" if whatif_pred == 1 else "success")

# What-if SHAP waterfall
if shap_vals_instance is not None and model_key in all_shap_values:
    explainer_path = os.path.join(MODELS_DIR, 'shap_values', f'{model_key}_explainer.pkl')
    if os.path.exists(explainer_path):
        try:
            with st.spinner("Computing what-if SHAP..."):
                wi_explainer = joblib.load(explainer_path)
                wi_sv_raw = wi_explainer.shap_values(whatif_df)
                if isinstance(wi_sv_raw, list):
                    wi_sv_raw = wi_sv_raw[1]
                wi_sv = np.array(wi_sv_raw).flatten()

            st.markdown(f'''
            <div class="card-title" style="margin-top: 16px;">
                {icon("magnify", color="#4d9de0", size=14)} &nbsp;
                SHAP Waterfall — What-If State
            </div>
            ''', unsafe_allow_html=True)

            fig_wi_wf = shap_waterfall_plotly(
                wi_sv, expected_val, feature_names,
                whatif_instance.values,
                model_name=f"{model_full_name} (What-If)",
                top_n=12, height=460
            )
            st.plotly_chart(fig_wi_wf, use_container_width=True)
        except Exception as e:
            warning_panel(f"What-if SHAP computation failed: {e}")
