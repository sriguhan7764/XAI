"""
CreditXAI Enterprise — Local Explainability
Per-instance SHAP waterfall, force plot, decision plot, LIME, and multi-model comparison.
"""
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(
    page_title="Local Explainability — CreditXAI",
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
top_nav('03')

import numpy as np
import pandas as pd
import json
import joblib

from explainability.local_xai import (
    shap_waterfall_plotly, shap_force_plotly, shap_decision_plot,
    lime_to_plotly, multi_model_shap_comparison, shap_agreement_score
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


@st.cache_resource(show_spinner=False)
def load_all_explainers():
    explainers = {}
    for k in ['lr', 'rf', 'xgb', 'lgbm']:
        p = os.path.join(MODELS_DIR, 'shap_values', f'{k}_explainer.pkl')
        if os.path.exists(p):
            explainers[k] = joblib.load(p)
    return explainers


@st.cache_data(show_spinner=False)
def load_all_shap_values():
    all_sv = {}
    all_ev = {}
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
        X = pd.read_parquet(xp)
        y = pd.read_parquet(yp).iloc[:, 0]
        return X, y
    return None, None


@st.cache_data(show_spinner=False)
def load_train_data():
    xp = os.path.join(PROCESSED_DIR, 'X_train.parquet')
    if os.path.exists(xp):
        return pd.read_parquet(xp)
    return None


@st.cache_data(show_spinner=False)
def load_feature_names():
    fp = os.path.join(PROCESSED_DIR, 'feature_names.json')
    if os.path.exists(fp):
        with open(fp) as f:
            return json.load(f)
    return None


@st.cache_data(show_spinner=False)
def compute_lime_cached(instance_idx, model_key):
    """LIME computation cached per instance and model."""
    try:
        import lime.lime_tabular
        X_tr = load_train_data()
        X_te, _ = load_test_data()
        feat_names = load_feature_names()
        models = load_all_models()
        model = models.get(model_key)

        if X_tr is None or X_te is None or feat_names is None or model is None:
            return None

        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_tr.values.astype(float),
            feature_names=feat_names,
            class_names=['Good Risk', 'Bad Risk'],
            mode='classification',
            kernel_width=0.25,
            random_state=42,
            verbose=False,
        )
        exp = explainer.explain_instance(
            X_te.iloc[instance_idx].values.astype(float),
            model.predict_proba,
            num_features=12,
            num_samples=3000,
        )
        return exp
    except Exception:
        return None


# ── LOAD ─────────────────────────────────────────────────────────────────────
with st.spinner("Loading artifacts..."):
    all_models = load_all_models()
    all_explainers = load_all_explainers()
    all_shap_values, all_expected_vals = load_all_shap_values()
    X_test, y_test = load_test_data()
    X_train = load_train_data()
    feature_names = load_feature_names()

if not all_models:
    warning_panel(
        "No trained models found. Run <code>python src/model_training.py</code> "
        "from the project root."
    )
    st.stop()

if feature_names is None or X_test is None or y_test is None:
    warning_panel("Feature names or test data missing.")
    st.stop()

page_header("target", "Local Explainability",
            "Per-instance SHAP waterfall, force plot, decision plot, LIME, and multi-model SHAP comparison.")

# ── CONTROLS ─────────────────────────────────────────────────────────────────
_ctrl1, _ctrl2, _ctrl3 = st.columns([3, 2, 3])
with _ctrl1:
    n_test = len(X_test)
    instance_idx = st.slider("Test Instance Index", min_value=0, max_value=n_test - 1, value=0, step=1)
with _ctrl2:
    model_choice = st.radio("Model", list(MODEL_KEY_MAP.keys()), horizontal=True)

model_key = MODEL_KEY_MAP[model_choice]
model = all_models.get(model_key)
model_full_name = MODEL_FULL_NAMES[model_key]

if model is None:
    warning_panel(f"Model '{model_full_name}' not loaded.")
    st.stop()

# ── INSTANCE INFO ─────────────────────────────────────────────────────────────
instance = X_test.iloc[instance_idx]
actual_label = int(y_test.iloc[instance_idx])
predicted_proba = model.predict_proba(instance.values.reshape(1, -1))[0]
predicted_class = int(predicted_proba[1] >= 0.5)
prob_bad = predicted_proba[1]
prob_good = predicted_proba[0]

actual_text = "Bad Risk" if actual_label == 1 else "Good Risk"
pred_text = "Bad Risk" if predicted_class == 1 else "Good Risk"
correct = actual_label == predicted_class

status_badge = badge("correct", "fair") if correct else badge("incorrect", "biased")

# Instance summary row
col_idx, col_actual, col_pred, col_prob = st.columns(4)
with col_idx:
    metric_card(f"#{instance_idx}", "Test Instance", "")
with col_actual:
    metric_card(actual_text, "Actual Label",
                "success" if actual_label == 0 else "danger")
with col_pred:
    metric_card(pred_text, "Model Prediction",
                "success" if predicted_class == 0 else "danger")
with col_prob:
    metric_card(f"{prob_bad*100:.1f}%", "P(Default)", "danger" if prob_bad >= 0.5 else "success")

st.markdown(f'''
<div style="padding: 8px 0; font-family: Syne, sans-serif; font-size: 0.80rem;
            color: var(--text-tertiary);">
    Prediction verdict: {status_badge} &nbsp;&mdash;&nbsp; Model: {model_full_name}
</div>
''', unsafe_allow_html=True)

section_divider()

# ── APPLICANT PROFILE CARD ────────────────────────────────────────────────────
st.markdown(f'''
<div class="card-title">
    {icon("report", color="#4d9de0", size=14)} &nbsp; Applicant Feature Profile
</div>
''', unsafe_allow_html=True)

# Show top 12 features (avoid cluttering with 20+ columns)
top_feat_idx = np.argsort(np.abs(instance.values))[::-1][:12]
profile_rows = ''
for fi in top_feat_idx:
    feat = feature_names[fi]
    val = instance.values[fi]
    profile_rows += f'<tr><td>{feat.replace("_", " ")}</td><td class="num">{val:.4f}</td></tr>'

remaining = len(feature_names) - 12
st.html(f'<div style="overflow-x:auto;"><table class="data-table" style="max-width:600px;"><thead><tr><th>Feature</th><th>Scaled Value</th></tr></thead><tbody>{profile_rows}<tr><td style="color:var(--text-tertiary);font-style:italic;" colspan="2">... and {remaining} more features</td></tr></tbody></table></div>')

section_divider()

# ── ROW A: SHAP WATERFALL + DECISION PLOT ────────────────────────────────────
shap_vals_instance = None
expected_val = 0.5

if model_key in all_shap_values:
    sv_matrix = all_shap_values[model_key]
    if instance_idx < len(sv_matrix):
        shap_vals_instance = sv_matrix[instance_idx]
        expected_val = all_expected_vals.get(model_key, 0.5)

col_wf, col_dp = st.columns(2)

with col_wf:
    st.markdown(f'''
    <div class="card-title">
        {icon("magnify", color="#4d9de0", size=14)} &nbsp; SHAP Waterfall — {model_full_name}
    </div>
    ''', unsafe_allow_html=True)
    if shap_vals_instance is not None:
        fig_wf = shap_waterfall_plotly(
            shap_vals_instance, expected_val,
            feature_names, instance.values,
            model_name=model_full_name, top_n=12, height=480
        )
        st.plotly_chart(fig_wf, use_container_width=True)
    else:
        info_panel("SHAP values not available for this model.")

with col_dp:
    st.markdown(f'''
    <div class="card-title">
        {icon("chart_bar", color="#4d9de0", size=14)} &nbsp; SHAP Decision Plot — {model_full_name}
    </div>
    ''', unsafe_allow_html=True)
    if shap_vals_instance is not None:
        fig_dp = shap_decision_plot(
            shap_vals_instance, expected_val,
            feature_names, top_n=12, height=480
        )
        st.plotly_chart(fig_dp, use_container_width=True)
    else:
        info_panel("SHAP values not available for this model.")

section_divider()

# ── ROW B: LIME + SHAP FORCE PLOT ───────────────────────────────────────────
col_lime, col_fp = st.columns(2)

with st.spinner("Computing LIME (cached per instance)..."):
    lime_exp = compute_lime_cached(instance_idx, model_key)

with col_lime:
    st.markdown(f'''
    <div class="card-title">
        {icon("layers", color="#4d9de0", size=14)} &nbsp; LIME Local Explanation — {model_full_name}
    </div>
    ''', unsafe_allow_html=True)
    if lime_exp is not None:
        fig_lime = lime_to_plotly(lime_exp, feature_names, height=420)
        st.plotly_chart(fig_lime, use_container_width=True)
    else:
        info_panel("LIME computation failed or training data unavailable.")

with col_fp:
    st.markdown(f'''
    <div class="card-title">
        {icon("compare", color="#4d9de0", size=14)} &nbsp; SHAP Force Plot — {model_full_name}
    </div>
    ''', unsafe_allow_html=True)
    if shap_vals_instance is not None:
        fig_force = shap_force_plotly(
            shap_vals_instance, expected_val,
            feature_names, model_name=model_full_name, height=200
        )
        st.plotly_chart(fig_force, use_container_width=True)

        info_panel(
            "Force plot shows how each feature pushes the prediction away from the base value E[f(x)]. "
            "Red bars push toward Bad Risk; green bars push toward Good Risk."
        )
    else:
        info_panel("SHAP values not available for this model.")

section_divider()

# ── SHAP-LIME AGREEMENT ───────────────────────────────────────────────────────
st.markdown(f'''
<div class="card-title">
    {icon("check", color="#4d9de0", size=14)} &nbsp; SHAP–LIME Agreement Analysis
</div>
''', unsafe_allow_html=True)

if shap_vals_instance is not None and lime_exp is not None:
    agreement = shap_agreement_score(shap_vals_instance, lime_exp, feature_names, top_k=5)

    agree_col1, agree_col2, agree_col3 = st.columns(3)
    with agree_col1:
        metric_card(
            f"{agreement['agreement_pct']*100:.0f}%",
            "Top-5 Feature Agreement",
            "success" if agreement['agreement_pct'] >= 0.6 else "warning"
        )
    with agree_col2:
        metric_card(
            f"{agreement['spearman_corr']:.3f}",
            "Spearman Rank Correlation",
            "success" if agreement['spearman_corr'] >= 0.5 else "warning"
        )
    with agree_col3:
        n_common = len(agreement['common_top_k'])
        metric_card(f"{n_common}/5", "Common Top Features", "")

    if agreement['common_top_k']:
        st.markdown(f'''
        <div class="card" style="margin-top: 12px;">
            <div class="card-title">Features Agreed Upon by Both Methods</div>
            <div style="display: flex; flex-wrap: wrap; gap: 8px; padding-top: 4px;">
                {''.join(
                    f'<span style="font-family: JetBrains Mono, monospace; font-size: 0.78rem; '
                    f'padding: 4px 10px; background: var(--success-dim); '
                    f'color: var(--success); border-radius: 4px; '
                    f'border: 1px solid rgba(46,204,113,0.3);">'
                    f'{icon("check", color="#2ecc71", size=11)} {feat}</span>'
                    for feat in agreement['common_top_k']
                )}
            </div>
        </div>
        ''', unsafe_allow_html=True)

    if agreement['spearman_corr'] < 0.4:
        warning_panel(
            "Low SHAP-LIME agreement may indicate model non-linearity or high feature correlations. "
            "Both explanations should be considered together with domain expertise."
        )
    else:
        info_panel(
            "SHAP and LIME show consistent feature rankings for this instance, "
            "providing higher confidence in the explanation."
        )
else:
    info_panel("Agreement analysis requires both SHAP values and LIME to be available.")

section_divider()

# ── MULTI-MODEL SHAP COMPARISON ───────────────────────────────────────────────
st.markdown(f'''
<div class="card-title">
    {icon("compare", color="#4d9de0", size=14)} &nbsp; Multi-Model SHAP Comparison — Instance #{instance_idx}
</div>
''', unsafe_allow_html=True)

available_keys = [k for k in ['lr', 'rf', 'xgb', 'lgbm'] if k in all_shap_values]

if len(available_keys) >= 2 and instance_idx < len(list(all_shap_values.values())[0]):
    try:
        fig_multi = multi_model_shap_comparison(
            all_shap_values, all_expected_vals,
            feature_names, instance_idx,
            model_keys=available_keys,
            model_names=MODEL_FULL_NAMES,
            top_n=8
        )
        st.plotly_chart(fig_multi, use_container_width=True)

        info_panel(
            "Comparing SHAP feature attributions across all trained models for the same instance. "
            "Consistent bars across models indicate robust, reliable feature contributions. "
            "Divergent patterns suggest model-specific behavior worth investigating."
        )
    except Exception as e:
        warning_panel(f"Multi-model comparison failed: {e}")
else:
    info_panel(
        "Multi-model SHAP comparison requires pre-computed SHAP values for at least 2 models. "
        "Run the training pipeline to generate SHAP artifacts."
    )
