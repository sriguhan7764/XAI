"""
CreditXAI Enterprise — Risk Prediction
Individual credit risk assessment with SHAP, LIME, and counterfactual suggestions.
"""
import streamlit as st
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(
    page_title="Risk Prediction — CreditXAI",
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
top_nav('01')

import numpy as np
import pandas as pd
import json
import joblib

from components.charts import plot_risk_gauge
from explainability.local_xai import (
    shap_waterfall_plotly, lime_to_plotly, shap_agreement_score,
    compute_lime_explanation
)
from explainability.counterfactual import get_actionable_suggestions

# ── PATHS ───────────────────────────────────────────────────────────────────
ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
MODELS_DIR = os.path.join(ROOT, 'models')
PROCESSED_DIR = os.path.join(ROOT, 'data', 'processed')


# ── CACHED LOADERS ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    keys = ['lr', 'rf', 'xgb', 'lgbm']
    models = {}
    for k in keys:
        p = os.path.join(MODELS_DIR, f'{k}_model.pkl')
        if os.path.exists(p):
            models[k] = joblib.load(p)
    return models


@st.cache_resource(show_spinner=False)
def load_explainers():
    keys = ['lr', 'rf', 'xgb', 'lgbm']
    explainers = {}
    for k in keys:
        p = os.path.join(MODELS_DIR, 'shap_values', f'{k}_explainer.pkl')
        if os.path.exists(p):
            explainers[k] = joblib.load(p)
    return explainers


@st.cache_resource(show_spinner=False)
def load_preprocessor():
    p = os.path.join(MODELS_DIR, 'preprocessor.pkl')
    if os.path.exists(p):
        return joblib.load(p)
    return None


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


# ── LOAD ARTIFACTS ──────────────────────────────────────────────────────────
with st.spinner("Loading models..."):
    models = load_models()
    explainers = load_explainers()
    preprocessor = load_preprocessor()
    X_train, y_train = load_train_data()
    feature_names = load_feature_names()

if not models:
    warning_panel(
        "No trained models found. Run <code>python src/model_training.py</code> "
        "from the project root to generate model artifacts."
    )
    st.stop()

if preprocessor is None or feature_names is None:
    warning_panel(
        "Preprocessor or feature names missing. "
        "Ensure <code>models/preprocessor.pkl</code> and "
        "<code>data/processed/feature_names.json</code> exist."
    )
    st.stop()

SCALER = preprocessor['scaler']
SCALE_COLS = preprocessor['scale_cols']
ORDINAL_MAPS = preprocessor['ordinal_maps']

MODEL_KEY_MAP = {
    'Logistic Regression': 'lr',
    'Random Forest': 'rf',
    'XGBoost': 'xgb',
    'LightGBM': 'lgbm',
}

page_header("gauge", "Risk Prediction", "Individual credit risk assessment with SHAP, LIME, and counterfactual analysis.")

# ── APPLICANT INPUT FORM ──────────────────────────────────────────────────────
st.html('<div style="background:#111318;border:1px solid #232736;border-radius:8px;padding:18px 22px 14px;margin-bottom:18px;"><div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#555d78;text-transform:uppercase;letter-spacing:.08em;margin-bottom:14px;">Applicant Profile</div></div>')

_f1, _f2, _f3, _f4, _f5 = st.columns([1, 1, 1, 1, 1])
with _f1:
    age = st.number_input("Age", min_value=18, max_value=75, value=35, step=1)
    sex = st.selectbox("Sex", ["male", "female"])
with _f2:
    job = st.selectbox("Job", [0, 1, 2, 3],
                       format_func=lambda x: {0: "Unskilled (non-res.)",
                                              1: "Unskilled (res.)",
                                              2: "Skilled",
                                              3: "Highly Skilled"}[x])
    housing = st.selectbox("Housing", ["own", "free", "rent"])
with _f3:
    saving_accounts = st.selectbox("Savings", ["little", "moderate", "quite rich", "rich", "unknown"])
    checking_account = st.selectbox("Checking", ["little", "moderate", "rich", "unknown"])
with _f4:
    credit_amount = st.number_input("Credit Amount (DM)", min_value=250, max_value=20000, value=3000, step=50)
    duration = st.number_input("Duration (months)", min_value=4, max_value=72, value=24, step=1)
with _f5:
    purpose = st.selectbox("Purpose", ["car", "furniture/equipment", "radio/TV", "domestic appliances",
                                        "repairs", "education", "business", "vacation/others"])
    model_choice = st.selectbox("Model", list(MODEL_KEY_MAP.keys()))

run_btn = st.button("Run Assessment", use_container_width=True, type="primary")


# ── PREPROCESSING ────────────────────────────────────────────────────────────
def preprocess_single_instance(age, sex, job, housing, saving_accounts,
                                checking_account, credit_amount, duration,
                                purpose, feature_names, scaler, scale_cols,
                                ordinal_maps):
    """Replicate training preprocessing for a single applicant."""

    # Normalize saving/checking (map 'unknown' to 'little')
    sa = saving_accounts if saving_accounts != 'unknown' else 'little'
    ca = checking_account if checking_account != 'unknown' else 'little'

    # Ordinal encoding
    sa_map = {v: i for i, v in enumerate(ordinal_maps['saving_accounts'])}
    ca_map = {v: i for i, v in enumerate(ordinal_maps['checking_account'])}
    sa_enc = sa_map.get(sa, 0)
    ca_enc = ca_map.get(ca, 0)

    # Engineered features
    debt_to_income = credit_amount / (duration * 100 + 1e-6)
    log_credit = np.log1p(credit_amount)
    credit_per_month = credit_amount / (duration + 1e-6)
    high_credit_flag = int(credit_amount > 5000)
    long_duration_flag = int(duration > 36)

    # Base dict matching training column order
    row = {
        'age': float(age),
        'credit_amount': float(credit_amount),
        'duration': float(duration),
        'debt_to_income_proxy': debt_to_income,
        'log_credit_amount': log_credit,
        'credit_per_month': credit_per_month,
        'high_credit_flag': high_credit_flag,
        'long_duration_flag': long_duration_flag,
        'saving_accounts': float(sa_enc),
        'checking_account': float(ca_enc),
        'job': float(job),
        # One-hot: sex (drop_first → male is 1, reference is female)
        'sex_male': int(sex == 'male'),
        # Housing: drop_first keeps 'own' as reference; free and rent
        'housing_free': int(housing == 'free'),
        'housing_rent': int(housing == 'rent'),
        # Purpose: reference = business; others are dummies
        'purpose_car': int(purpose == 'car'),
        'purpose_domestic appliances': int(purpose == 'domestic appliances'),
        'purpose_education': int(purpose == 'education'),
        'purpose_furniture/equipment': int(purpose == 'furniture/equipment'),
        'purpose_radio/TV': int(purpose == 'radio/TV'),
        'purpose_repairs': int(purpose == 'repairs'),
        'purpose_vacation/others': int(purpose == 'vacation/others'),
    }

    # Build DataFrame in correct column order
    df = pd.DataFrame([row])

    # Align to training feature names: add missing cols as 0, drop extras
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    # Scale numeric features
    sc_present = [c for c in scale_cols if c in df.columns]
    df[sc_present] = scaler.transform(df[sc_present])

    return df


# ── RUN PREDICTION ──────────────────────────────────────────────────────────
if run_btn or True:  # Always compute on load (sidebar changes trigger rerun)
    model_key = MODEL_KEY_MAP[model_choice]
    model = models.get(model_key)

    if model is None:
        warning_panel(f"Model '{model_choice}' not found in loaded artifacts.")
        st.stop()

    instance_df = preprocess_single_instance(
        age, sex, job, housing, saving_accounts, checking_account,
        credit_amount, duration, purpose,
        feature_names, SCALER, SCALE_COLS, ORDINAL_MAPS
    )

    proba = model.predict_proba(instance_df)[0]
    prob_good = proba[0]
    prob_bad = proba[1]
    pred_class = int(prob_bad >= 0.5)

    # ── APPLICANT PROFILE STRIP (top of page) ────────────────────────────────
    verdict_class = "rejected" if pred_class == 1 else "approved"
    verdict_label = "HIGH DEFAULT RISK" if pred_class == 1 else "CREDIT APPROVED"
    verdict_color = "#e74c3c" if pred_class == 1 else "#2ecc71"

    st.markdown(f'''
    <div style="background:#111318;border:1px solid #232736;border-radius:8px;
                padding:16px 24px;margin-bottom:18px;display:flex;
                align-items:center;gap:24px;flex-wrap:wrap;">
        <div style="min-width:160px;">
            <div style="font-family:DM Mono,monospace;font-size:0.68rem;
                        color:#555d78;text-transform:uppercase;letter-spacing:.08em;
                        margin-bottom:4px;">Applicant Summary</div>
            <div style="font-family:JetBrains Mono,monospace;font-size:0.82rem;color:#e8eaf0;">
                Age {age} &bull; {sex.title()} &bull; Job {job} &bull; {housing.title()}
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:0.78rem;color:#8a90a8;margin-top:2px;">
                {purpose.title()} &bull; {saving_accounts} savings &bull; {checking_account} checking
            </div>
        </div>
        <div style="border-left:1px solid #232736;height:52px;"></div>
        <div>
            <div style="font-family:DM Mono,monospace;font-size:0.68rem;
                        color:#555d78;text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px;">
                Credit Amount
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:1.1rem;
                        font-weight:600;color:#e8eaf0;">DM {credit_amount:,}</div>
        </div>
        <div>
            <div style="font-family:DM Mono,monospace;font-size:0.68rem;
                        color:#555d78;text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px;">
                Duration
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:1.1rem;
                        font-weight:600;color:#e8eaf0;">{duration} mo</div>
        </div>
        <div>
            <div style="font-family:DM Mono,monospace;font-size:0.68rem;
                        color:#555d78;text-transform:uppercase;letter-spacing:.08em;margin-bottom:4px;">
                Model
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:0.82rem;color:#4d9de0;">{model_choice}</div>
        </div>
        <div style="margin-left:auto;text-align:right;">
            <div style="font-family:DM Mono,monospace;font-size:0.68rem;
                        color:#555d78;text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px;">
                Assessment
            </div>
            <div style="font-family:JetBrains Mono,monospace;font-size:1.4rem;
                        font-weight:700;color:{verdict_color};">{prob_bad*100:.1f}%</div>
            <div style="font-family:DM Mono,monospace;font-size:0.72rem;
                        color:{verdict_color};letter-spacing:.06em;">{verdict_label}</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)

    # ── ROW 1: GAUGE + VERDICT ───────────────────────────────────────────────
    col_gauge, col_verdict = st.columns([55, 45])

    with col_gauge:
        fig_gauge = plot_risk_gauge(prob_bad, height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_verdict:
        prob_color_good = "#2ecc71" if pred_class == 0 else "#8a90a8"
        prob_color_bad = "#e74c3c" if pred_class == 1 else "#8a90a8"

        st.markdown(f'''
        <div class="approval-card {verdict_class}">
            <div class="approval-label">{verdict_label}</div>
            <div class="approval-prob">{prob_bad*100:.1f}%</div>
            <div style="margin-top: 12px;">
                <div style="font-family: JetBrains Mono, monospace; font-size: 0.78rem;
                            color: {prob_color_good}; margin-bottom: 4px;">
                    P(Good): {prob_good*100:.1f}%
                </div>
                <div style="font-family: JetBrains Mono, monospace; font-size: 0.78rem;
                            color: {prob_color_bad};">
                    P(Bad): &nbsp;{prob_bad*100:.1f}%
                </div>
            </div>
            <div style="margin-top: 12px; display:flex; gap:8px; flex-wrap:wrap;">
                <div style="font-family:JetBrains Mono,monospace;font-size:0.72rem;
                            color:#8a90a8;margin-top:8px;">
                    P(Good) {prob_good*100:.1f}% &nbsp;|&nbsp; P(Bad) {prob_bad*100:.1f}%
                </div>
            </div>
            <div style="margin-top: 16px;border-top:1px solid rgba(255,255,255,0.08);
                        padding-top:12px;display:flex;gap:8px;flex-wrap:wrap;">
                <div style="font-family:JetBrains Mono,monospace;font-size:0.72rem;color:#555d78;">
                    Age {age} &bull; {sex.title()} &bull; DM {credit_amount:,} &bull; {duration}mo
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)

    section_divider()

    # ── ROW 2: SHAP WATERFALL ────────────────────────────────────────────────
    st.markdown(f'''
    <div class="card-title">
        {icon("magnify", color="#4d9de0", size=14)} &nbsp; SHAP Explanation — {model_choice}
    </div>
    ''', unsafe_allow_html=True)

    explainer = explainers.get(model_key)

    shap_vals_instance = None
    expected_val = 0.5

    if explainer is not None:
        try:
            sv_raw = explainer.shap_values(instance_df)
            if isinstance(sv_raw, list):
                sv_raw = sv_raw[1]
            shap_vals_instance = np.array(sv_raw).flatten()
            ev = explainer.expected_value
            if isinstance(ev, (list, np.ndarray)):
                ev = float(ev[1]) if len(np.atleast_1d(ev)) > 1 else float(np.atleast_1d(ev)[0])
            expected_val = float(ev)
        except Exception as e:
            warning_panel(f"SHAP computation failed: {e}")

    if shap_vals_instance is not None:
        feature_values_raw = instance_df.iloc[0].values
        fig_wf = shap_waterfall_plotly(
            shap_vals_instance, expected_val,
            feature_names, feature_values_raw,
            model_name=model_choice, top_n=14, height=500
        )
        st.plotly_chart(fig_wf, use_container_width=True)
    else:
        info_panel("SHAP explainer not available for this model. Train models to enable SHAP.")

    section_divider()

    # ── ROW 3: LIME + SHAP-LIME AGREEMENT ───────────────────────────────────
    col_lime, col_agree = st.columns([6, 4])

    lime_exp = None
    if X_train is not None:
        try:
            with st.spinner("Computing LIME explanation..."):
                # Build a temporary dataset with the instance appended
                X_combined = pd.concat([X_train, instance_df], ignore_index=True)
                X_combined_np = X_combined.values.astype(float)

                lime_explainer_local = __import__(
                    'lime.lime_tabular', fromlist=['LimeTabularExplainer']
                ).LimeTabularExplainer(
                    X_train.values.astype(float),
                    feature_names=feature_names,
                    class_names=['Good Risk', 'Bad Risk'],
                    mode='classification',
                    kernel_width=0.25,
                    random_state=42,
                    verbose=False,
                )
                lime_exp = lime_explainer_local.explain_instance(
                    instance_df.iloc[0].values.astype(float),
                    model.predict_proba,
                    num_features=12,
                    num_samples=3000,
                )
        except Exception as e:
            lime_exp = None

    with col_lime:
        st.markdown(f'''
        <div class="card-title">
            {icon("chart_bar", color="#4d9de0", size=14)} &nbsp; LIME Local Explanation
        </div>
        ''', unsafe_allow_html=True)
        if lime_exp is not None:
            fig_lime = lime_to_plotly(lime_exp, feature_names, height=420)
            st.plotly_chart(fig_lime, use_container_width=True)
        else:
            info_panel("LIME requires training data. Ensure data/processed/X_train.parquet exists.")

    with col_agree:
        st.markdown(f'''
        <div class="card-title">
            {icon("compare", color="#4d9de0", size=14)} &nbsp; SHAP–LIME Agreement
        </div>
        ''', unsafe_allow_html=True)

        if shap_vals_instance is not None and lime_exp is not None:
            agreement = shap_agreement_score(shap_vals_instance, lime_exp, feature_names, top_k=5)
            metric_card(
                f"{agreement['agreement_pct']*100:.0f}%",
                "Top-5 Feature Agreement",
                color_class="success" if agreement['agreement_pct'] >= 0.6 else "warning"
            )
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            metric_card(
                f"{agreement['spearman_corr']:.3f}",
                "Spearman Rank Correlation",
                color_class="success" if agreement['spearman_corr'] >= 0.5 else "warning"
            )
            if agreement['common_top_k']:
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                st.markdown(f'''
                <div class="card" style="margin-top:4px;">
                    <div class="card-title">Common Top-5 Features</div>
                    {''.join(
                        f'<div style="font-family: JetBrains Mono, monospace; font-size: 0.78rem; '
                        f'color: var(--text-secondary); padding: 4px 0; '
                        f'border-bottom: 1px solid var(--border);">'
                        f'{icon("check", color="#2ecc71", size=12)} &nbsp;{feat}</div>'
                        for feat in agreement['common_top_k']
                    )}
                </div>
                ''', unsafe_allow_html=True)
        else:
            info_panel("Agreement score requires both SHAP and LIME to be available.")

    section_divider()

    # ── ROW 4: COUNTERFACTUAL SUGGESTIONS ────────────────────────────────────
    st.markdown(f'''
    <div class="card-title">
        {icon("branch", color="#4d9de0", size=14)} &nbsp; Counterfactual Suggestions
    </div>
    ''', unsafe_allow_html=True)

    if shap_vals_instance is not None:
        suggestions = get_actionable_suggestions(
            shap_vals_instance, feature_names, pred_class,
            top_n=5, immutable=['age', 'sex_male', 'sex_female']
        )

        if suggestions:
            header = '<div class="card card-warning" style="margin-bottom:12px;"><div style="font-family:Syne,sans-serif;font-size:0.82rem;color:var(--text-secondary);margin-bottom:12px;">To change the outcome from <strong>HIGH DEFAULT RISK</strong>, consider the following actions:</div><div style="overflow-x:auto;"><table class="data-table" style="width:100%;"><thead><tr><th>Feature</th><th>Direction</th><th>SHAP Impact</th><th>Description</th></tr></thead><tbody>'
            rows = ''
            for s in suggestions:
                dir_color = '#e74c3c' if s['direction'] == 'Decrease' else '#2ecc71'
                rows += f'<tr><td>{s["feature"].replace("_", " ")}</td><td style="color:{dir_color};">{s["direction"]}</td><td style="text-align:right;color:#e74c3c;">{s["shap_impact"]:+.4f}</td><td style="color:#8a90a8;">{s["description"]}</td></tr>'
            footer = '</tbody></table></div></div>'
            st.html(header + rows + footer)
        else:
            if pred_class == 0:
                info_panel(
                    "Applicant is predicted as Good Risk. "
                    "No corrective actions required. Maintain current financial profile."
                )
            else:
                info_panel("No actionable suggestions generated. Try the Counterfactual Analysis page.")
    else:
        info_panel("Counterfactual suggestions require SHAP values. Train models to enable this feature.")
