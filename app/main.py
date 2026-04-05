"""
CreditXAI Enterprise — Home / System Overview
"""
import streamlit as st
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

st.set_page_config(
    page_title="CreditXAI Enterprise",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='7' stroke='%234d9de0' stroke-width='1.5' fill='none'/><circle cx='8' cy='8' r='3' fill='%234d9de0'/></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

from components.layout import (
    inject_css, sidebar_logo, page_header, metric_card,
    icon, info_panel, section_divider, badge, warning_panel, ICONS
)

inject_css()
sidebar_logo()

# ── SIDEBAR: MODEL STATUS ───────────────────────────────────────────────────
ROOT = os.path.join(os.path.dirname(__file__), '..')
METRICS_PATH = os.path.join(ROOT, 'models', 'metrics.json')

models_loaded = os.path.exists(METRICS_PATH)

if models_loaded:
    with open(METRICS_PATH, 'r') as f:
        metrics_data = json.load(f)
    test_metrics = metrics_data.get('test_metrics', {})
    status_dot = '<span class="status-dot ok"></span>'
    status_label = 'Models Online'
else:
    test_metrics = {}
    status_dot = '<span class="status-dot err"></span>'
    status_label = 'Models Not Found'

st.sidebar.markdown(f'''
<div style="padding: 14px 20px; border-bottom: 1px solid var(--border);">
    <div style="font-family: DM Mono, monospace; font-size: 0.75rem; color: var(--text-tertiary);
                text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px;">
        System Status
    </div>
    <div style="display: flex; align-items: center; gap: 6px;
                font-family: JetBrains Mono, monospace; font-size: 0.82rem; color: var(--text-secondary);">
        {status_dot} {status_label}
    </div>
</div>
''', unsafe_allow_html=True)

MODEL_DISPLAY = {
    'lr': 'Logistic Regression',
    'rf': 'Random Forest',
    'xgb': 'XGBoost',
    'lgbm': 'LightGBM',
}

if test_metrics:
    st.sidebar.markdown('''
    <div style="padding: 12px 20px 6px; font-family: DM Mono, monospace; font-size: 0.72rem;
                color: var(--text-tertiary); text-transform: uppercase; letter-spacing: 0.08em;">
        Model AUC Scores
    </div>
    ''', unsafe_allow_html=True)

    for key, name in MODEL_DISPLAY.items():
        auc = test_metrics.get(key, {}).get('roc_auc', None)
        if auc is not None:
            bar_w = int(auc * 100)
            st.sidebar.markdown(f'''
            <div style="padding: 6px 20px 10px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                    <span style="font-family: JetBrains Mono, monospace; font-size: 0.75rem;
                                 color: var(--text-secondary);">{name}</span>
                    <span style="font-family: JetBrains Mono, monospace; font-size: 0.75rem;
                                 color: var(--accent);">{auc:.4f}</span>
                </div>
                <div style="height: 3px; background: var(--bg-tertiary); border-radius: 2px;">
                    <div style="width: {bar_w}%; height: 100%; background: var(--accent);
                                border-radius: 2px;"></div>
                </div>
            </div>
            ''', unsafe_allow_html=True)

st.sidebar.markdown('<hr style="border-color: var(--border); margin: 8px 0;">', unsafe_allow_html=True)
st.sidebar.markdown('''
<div style="padding: 8px 20px;">
    <div style="font-family: DM Mono, monospace; font-size: 0.72rem; color: var(--text-tertiary);
                text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px;">
        Navigation
    </div>
    <div style="font-family: Syne, sans-serif; font-size: 0.78rem; color: var(--text-secondary);
                line-height: 2.0;">
        01 Risk Prediction<br>
        02 Global Explainability<br>
        03 Local Explainability<br>
        04 Counterfactual Analysis
    </div>
</div>
''', unsafe_allow_html=True)

# ── HERO SECTION ────────────────────────────────────────────────────────────
st.markdown(f'''
<div style="padding: 48px 0 36px; border-bottom: 1px solid var(--border); margin-bottom: 32px;">
    <div style="display: flex; align-items: center; gap: 14px; margin-bottom: 16px;">
        <div style="width: 52px; height: 52px; background: var(--accent-dim);
                    border: 1px solid var(--border-accent); border-radius: 8px;
                    display: flex; align-items: center; justify-content: center;">
            {icon("shield", color="#4d9de0", size=26)}
        </div>
        <div>
            <div style="font-family: DM Mono, monospace; font-size: 0.72rem; color: var(--text-tertiary);
                        text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px;">
                CreditXAI Enterprise v2.0
            </div>
            <h1 style="font-family: DM Mono, monospace; font-size: 2.0rem; font-weight: 500;
                       color: var(--text-primary); margin: 0; line-height: 1.15;">
                Fair &amp; Explainable Credit Risk Intelligence
            </h1>
        </div>
    </div>
    <p style="font-family: Syne, sans-serif; font-size: 0.95rem; color: var(--text-secondary);
              max-width: 760px; line-height: 1.7; margin: 0;">
        Production-grade XAI platform for credit risk modelling. Combines four ML models with
        comprehensive explainability methods, fairness auditing, and regulatory alignment tooling.
        Built for GDPR Article 22, Basel III model risk, and SR 11-7 compliance.
    </p>
</div>
''', unsafe_allow_html=True)

# ── METRIC STRIP ────────────────────────────────────────────────────────────
cols = st.columns(6)
strip_data = [
    ("1,000", "Applicants", ""),
    ("4", "ML Models", "success"),
    ("8+", "XAI Methods", ""),
    ("5", "Fairness Metrics", "warning"),
    ("10", "Dashboard Pages", ""),
    ("3", "Regulatory Refs", "success"),
]
for col, (val, lbl, cls) in zip(cols, strip_data):
    with col:
        metric_card(val, lbl, color_class=cls)

section_divider()

# ── MAIN CONTENT: TWO COLUMNS ───────────────────────────────────────────────
left_col, right_col = st.columns([3, 2], gap="large")

PAGES = [
    ("gauge",       "01 — Risk Prediction",
     "Individual credit assessment with gauge chart, SHAP waterfall, LIME explanation, and counterfactual suggestions."),
    ("magnify",     "02 — Global Explainability",
     "Feature importance, SHAP beeswarm/mean-bar, PDP+ICE curves, and SHAP dependence plots across all models."),
    ("target",      "03 — Local Explainability",
     "Per-instance SHAP waterfall, force plot, decision plot, LIME, and multi-model SHAP comparison grid."),
    ("branch",      "04 — Counterfactual Analysis",
     "Manual counterfactual generation, what-if simulator, actionable suggestions, feasibility filtering."),
    ("compare",     "05 — Model Comparison",
     "Side-by-side ROC, PR curves, calibration diagrams, confusion matrices, and metric leaderboard."),
    ("chart_bar",   "06 — Fairness Audit",
     "Demographic parity, equal opportunity, disparate impact ratio, equalized odds across gender and age groups."),
    ("tree",        "07 — Surrogate Model",
     "Global decision-tree surrogate, rule extraction, fidelity metrics, and feature interaction analysis."),
    ("interaction", "08 — Feature Interactions",
     "SHAP interaction values, H-statistic, partial dependence interaction plots."),
    ("drift",       "09 — Model Monitoring",
     "Population stability index, SHAP drift, feature distribution shift, performance monitoring over time."),
    ("report",      "10 — Regulatory Report",
     "Auto-generated model card, GDPR Article 22 explanation document, Basel III risk model summary."),
]

with left_col:
    st.markdown(f'''
    <div style="font-family: DM Mono, monospace; font-size: 0.78rem; color: var(--text-tertiary);
                text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 16px;">
        {icon("report", color="#555d78", size=13)} &nbsp; Platform Modules
    </div>
    ''', unsafe_allow_html=True)

    for ic_name, title, desc in PAGES:
        st.markdown(f'''
        <div class="card" style="margin-bottom: 10px; display: flex; gap: 14px; align-items: flex-start;">
            <div style="width: 32px; height: 32px; min-width: 32px;
                        background: var(--accent-dim); border: 1px solid var(--border-accent);
                        border-radius: 5px; display: flex; align-items: center; justify-content: center;
                        color: var(--accent); margin-top: 2px;">
                {icon(ic_name, color="#4d9de0", size=15)}
            </div>
            <div>
                <div style="font-family: DM Mono, monospace; font-size: 0.85rem; font-weight: 500;
                            color: var(--text-primary); margin-bottom: 3px;">{title}</div>
                <div style="font-family: Syne, sans-serif; font-size: 0.78rem;
                            color: var(--text-tertiary); line-height: 1.5;">{desc}</div>
            </div>
        </div>
        ''', unsafe_allow_html=True)

with right_col:
    # XAI Methods
    st.markdown(f'''
    <div style="font-family: DM Mono, monospace; font-size: 0.78rem; color: var(--text-tertiary);
                text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 16px;">
        {icon("magnify", color="#555d78", size=13)} &nbsp; XAI Methods
    </div>
    <div class="card card-accent" style="margin-bottom: 16px;">
    ''', unsafe_allow_html=True)

    xai_methods = [
        ("SHAP TreeExplainer", "Tree-based exact Shapley values (RF, XGB, LGBM)"),
        ("SHAP LinearExplainer", "Linear model Shapley values (Logistic Regression)"),
        ("SHAP Waterfall Plot", "Per-instance feature contribution breakdown"),
        ("SHAP Force Plot", "Stacked bar push-pull visualization"),
        ("SHAP Decision Plot", "Cumulative contribution path to prediction"),
        ("SHAP Dependence Plot", "Marginal feature effect with interaction color"),
        ("LIME Tabular", "Local surrogate model, kernel-width 0.25, 5k samples"),
        ("PDP + ICE Curves", "Partial dependence + individual conditional expectations"),
        ("Surrogate Decision Tree", "Global interpretable proxy model with fidelity score"),
        ("Manual Counterfactuals", "Nearest feasible alternative instance generation"),
    ]

    methods_html = ''
    for name, detail in xai_methods:
        methods_html += f'''
        <div style="display: flex; gap: 10px; align-items: flex-start; padding: 7px 0;
                    border-bottom: 1px solid var(--border);">
            <span style="color: var(--success); margin-top: 1px; flex-shrink: 0;">
                {icon("check", color="#2ecc71", size=13)}
            </span>
            <div>
                <div style="font-family: JetBrains Mono, monospace; font-size: 0.79rem;
                            color: var(--text-primary);">{name}</div>
                <div style="font-family: Syne, sans-serif; font-size: 0.72rem;
                            color: var(--text-tertiary); line-height: 1.4;">{detail}</div>
            </div>
        </div>'''

    st.markdown(methods_html + '</div>', unsafe_allow_html=True)

    # Regulatory Alignment
    st.markdown(f'''
    <div style="font-family: DM Mono, monospace; font-size: 0.78rem; color: var(--text-tertiary);
                text-transform: uppercase; letter-spacing: 0.08em; margin: 20px 0 12px;">
        {icon("shield", color="#555d78", size=13)} &nbsp; Regulatory Alignment
    </div>
    <div class="card" style="margin-bottom: 12px;">
    ''', unsafe_allow_html=True)

    regs = [
        ("GDPR Art. 22", "Right to explanation for automated decisions",
         "Covered by SHAP waterfall + LIME on every prediction"),
        ("Basel III / SR 11-7", "Model risk management, validation documentation",
         "Model cards, cross-validation, stability monitoring"),
        ("EU AI Act (Draft)", "High-risk AI system transparency requirements",
         "Fairness audit, logging, human oversight hooks"),
    ]

    reg_html = ''
    for ref, title, coverage in regs:
        reg_html += f'''
        <div style="padding: 10px 0; border-bottom: 1px solid var(--border);">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-family: JetBrains Mono, monospace; font-size: 0.80rem;
                             color: var(--accent);">{ref}</span>
                {badge("covered", "fair")}
            </div>
            <div style="font-family: Syne, sans-serif; font-size: 0.78rem;
                        color: var(--text-primary); margin-bottom: 3px;">{title}</div>
            <div style="font-family: Syne, sans-serif; font-size: 0.72rem;
                        color: var(--text-tertiary);">{coverage}</div>
        </div>'''

    st.markdown(reg_html + '</div>', unsafe_allow_html=True)

    # Dataset note
    if not models_loaded:
        warning_panel(
            "Models not yet trained. Run <code>python src/model_training.py</code> "
            "from the project root to generate model artifacts."
        )
    else:
        info_panel(
            "All model artifacts loaded successfully. "
            "Navigate to any module using the sidebar."
        )

section_divider()

# Footer
st.markdown('''
<div style="display: flex; justify-content: space-between; align-items: center;
            padding: 12px 0; opacity: 0.5;">
    <span style="font-family: JetBrains Mono, monospace; font-size: 0.70rem;
                 color: var(--text-tertiary);">CreditXAI Enterprise v2.0 Research Edition</span>
    <span style="font-family: JetBrains Mono, monospace; font-size: 0.70rem;
                 color: var(--text-tertiary);">
        German Credit Dataset (UCI Statlog) &mdash; 1000 records &mdash; 20 features
    </span>
</div>
''', unsafe_allow_html=True)
