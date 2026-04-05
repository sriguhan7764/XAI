"""
Model Stability — CreditXAI Enterprise
Gini stability, per-fold analysis, score distribution monitoring.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

CHART_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(17,19,24,0.95)',
    font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
    title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
    xaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a'),
    yaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a'),
)

MODEL_COLORS = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}
MODEL_NAMES = {'lr': 'Logistic Reg.', 'rf': 'Random Forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM'}


def plot_gini_stability(cv_metrics_dict, height=400):
    """
    Box plot of per-fold Gini coefficients across models.
    """
    fig = go.Figure()
    for key, cv in cv_metrics_dict.items():
        per_fold_auc = cv.get('per_fold_auc', [])
        per_fold_gini = [2*a - 1 for a in per_fold_auc]
        color = MODEL_COLORS.get(key, '#8a90a8')
        fig.add_trace(go.Box(
            y=per_fold_gini,
            name=MODEL_NAMES.get(key, key),
            marker_color=color,
            line_color=color,
            boxmean=True,
            fillcolor=f'rgba{tuple(int(color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4)) + (0.2,)}',
        ))

    fig.add_hline(y=0, line_color='#555d78', line_dash='dot', line_width=1)
    fig.update_layout(
        **CHART_BASE,
        title='Gini Coefficient Stability — 5-Fold Cross-Validation',
        yaxis_title='Gini Coefficient',
        height=height,
        legend=dict(font=dict(color='#8a90a8', size=10)),
    )
    return fig


def plot_score_distribution(models_dict, X_test, y_test, height=420):
    """
    Score distribution histogram per model, split by true class.
    """
    from plotly.subplots import make_subplots
    keys = list(models_dict.keys())
    n = len(keys)
    cols = 2
    rows = (n + 1) // cols

    fig = make_subplots(rows=rows, cols=cols,
                        subplot_titles=[MODEL_NAMES.get(k, k) for k in keys],
                        horizontal_spacing=0.1, vertical_spacing=0.18)

    y_true = np.array(y_test)
    for idx, key in enumerate(keys):
        row = idx // cols + 1
        col = idx % cols + 1
        model = models_dict[key]
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            good_scores = y_proba[y_true == 0]
            bad_scores = y_proba[y_true == 1]
            fig.add_trace(go.Histogram(
                x=good_scores, name='Good Risk', nbinsx=25,
                marker_color='rgba(46,204,113,0.5)', showlegend=(idx==0),
            ), row=row, col=col)
            fig.add_trace(go.Histogram(
                x=bad_scores, name='Bad Risk', nbinsx=25,
                marker_color='rgba(231,76,60,0.5)', showlegend=(idx==0),
            ), row=row, col=col)
        except Exception:
            pass

        fig.update_xaxes(gridcolor='#232736', row=row, col=col)
        fig.update_yaxes(gridcolor='#232736', row=row, col=col)

    fig.update_layout(
        **CHART_BASE,
        barmode='overlay',
        title='Predicted Score Distributions — Good vs Bad Risk',
        height=height * rows // 2,
        legend=dict(font=dict(color='#8a90a8', size=10)),
    )
    return fig
