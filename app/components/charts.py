"""
Reusable Chart Builders — CreditXAI Enterprise
ROC curves, PR curves, confusion matrices, calibration, comparison plots.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

CHART_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(17,19,24,0.95)',
    font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
    title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
)
_AXIS_BASE = dict(gridcolor='#232736', zerolinecolor='#2e4a7a', linecolor='#232736')

MODEL_COLORS = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}
MODEL_NAMES = {'lr': 'Logistic Reg.', 'rf': 'Random Forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM'}


def plot_roc_curves(models_dict, X_test, y_test, height=500):
    """All 4 models on one ROC plot."""
    fig = go.Figure()

    # Random baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='#555d78', width=1.5, dash='dot'),
        name='Random Classifier',
        showlegend=True,
    ))

    y_true = np.array(y_test)
    for key, model in models_dict.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y_true, y_proba)
        color = MODEL_COLORS.get(key, '#8a90a8')
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{MODEL_NAMES.get(key, key)} (AUC={auc:.4f})',
            line=dict(color=color, width=2),
        ))

    fig.update_layout(
        **CHART_BASE,
        title='ROC Curves — All Models',
        height=height,
        legend=dict(
            font=dict(color='#8a90a8', size=10, family='JetBrains Mono'),
            bgcolor='rgba(17,19,24,0.9)',
            bordercolor='#232736',
            x=0.6, y=0.05,
        ),
    )
    fig.update_xaxes(**_AXIS_BASE, title='False Positive Rate')
    fig.update_yaxes(**_AXIS_BASE, title='True Positive Rate')
    return fig


def plot_pr_curves(models_dict, X_test, y_test, height=500):
    """Precision-Recall curves for all models."""
    fig = go.Figure()

    y_true = np.array(y_test)
    baseline = y_true.mean()

    fig.add_hline(y=baseline, line_color='#555d78', line_dash='dot',
                  annotation_text=f'Baseline: {baseline:.3f}',
                  annotation_font=dict(color='#555d78', size=9))

    for key, model in models_dict.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        from sklearn.metrics import average_precision_score
        ap = average_precision_score(y_true, y_proba)
        color = MODEL_COLORS.get(key, '#8a90a8')
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'{MODEL_NAMES.get(key, key)} (AP={ap:.4f})',
            line=dict(color=color, width=2),
        ))

    fig.update_layout(
        **CHART_BASE,
        title='Precision-Recall Curves — All Models',
        height=height,
        legend=dict(
            font=dict(color='#8a90a8', size=10, family='JetBrains Mono'),
            bgcolor='rgba(17,19,24,0.9)',
            bordercolor='#232736',
        ),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Recall')
    fig.update_yaxes(**_AXIS_BASE, title='Precision')
    return fig


def plot_calibration_curves(models_dict, X_test, y_test, height=500):
    """Reliability diagrams."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='#555d78', width=1.5, dash='dot'),
        name='Perfect Calibration',
    ))

    y_true = np.array(y_test)
    for key, model in models_dict.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=10)
        color = MODEL_COLORS.get(key, '#8a90a8')
        fig.add_trace(go.Scatter(
            x=mean_pred, y=frac_pos,
            mode='lines+markers',
            name=MODEL_NAMES.get(key, key),
            line=dict(color=color, width=2),
            marker=dict(size=6, color=color),
        ))

    fig.update_layout(
        **CHART_BASE,
        title='Calibration Curves — Reliability Diagrams',
        height=height,
        legend=dict(font=dict(color='#8a90a8', size=10)),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Mean Predicted Probability')
    fig.update_yaxes(**_AXIS_BASE, title='Fraction of Positives')
    return fig


def plot_confusion_matrices(models_dict, X_test, y_test, height=320):
    """4 normalized confusion matrices in a row."""
    keys = list(models_dict.keys())
    n = len(keys)
    fig = make_subplots(rows=1, cols=n,
                        subplot_titles=[MODEL_NAMES.get(k, k) for k in keys],
                        horizontal_spacing=0.08)

    y_true = np.array(y_test)
    for idx, key in enumerate(keys):
        model = models_dict[key]
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        labels = [['TN', 'FP'], ['FN', 'TP']]
        text = [[f'{labels[i][j]}<br>{cm_norm[i][j]:.1%}<br>({cm[i][j]})' for j in range(2)] for i in range(2)]

        fig.add_trace(go.Heatmap(
            z=cm_norm,
            colorscale=[[0, '#0d3a20'], [0.5, '#1e3a5c'], [1, '#4d9de0']],
            showscale=False,
            text=text,
            texttemplate='%{text}',
            textfont=dict(color='white', size=10, family='JetBrains Mono'),
            hoverinfo='skip',
            zmin=0, zmax=1,
        ), row=1, col=idx+1)

        fig.update_xaxes(
            ticktext=['Predicted Good', 'Predicted Bad'],
            tickvals=[0, 1], row=1, col=idx+1,
            tickfont=dict(size=9), gridcolor='#232736',
        )
        fig.update_yaxes(
            ticktext=['Actual Good', 'Actual Bad'],
            tickvals=[0, 1], row=1, col=idx+1,
            tickfont=dict(size=9), gridcolor='#232736',
        )

    fig.update_layout(
        **CHART_BASE,
        title='Confusion Matrices — Normalized (% of Actual)',
        height=height,
        margin=dict(l=80, r=20, t=70, b=60),
    )
    return fig


def plot_risk_gauge(prob_bad, height=300):
    """Animated gauge chart for risk score."""
    risk_score = prob_bad * 100

    fig = go.Figure(go.Indicator(
        mode='gauge+number+delta',
        value=risk_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': 'Default Risk Score',
            'font': {'color': '#8a90a8', 'family': 'DM Mono', 'size': 14}
        },
        number={
            'suffix': '%',
            'font': {'color': '#e8eaf0', 'family': 'JetBrains Mono', 'size': 36}
        },
        delta={
            'reference': 50,
            'valueformat': '.1f',
            'font': {'color': '#8a90a8', 'size': 12}
        },
        gauge={
            'axis': {
                'range': [0, 100],
                'tickcolor': '#555d78',
                'tickfont': {'color': '#555d78', 'family': 'JetBrains Mono', 'size': 10},
                'nticks': 6,
            },
            'bar': {'color': '#e74c3c' if risk_score >= 50 else '#2ecc71', 'thickness': 0.25},
            'bgcolor': '#1a1d26',
            'bordercolor': '#232736',
            'borderwidth': 1,
            'steps': [
                {'range': [0, 40], 'color': 'rgba(46,204,113,0.15)'},
                {'range': [40, 65], 'color': 'rgba(243,156,18,0.15)'},
                {'range': [65, 100], 'color': 'rgba(231,76,60,0.15)'},
            ],
            'threshold': {
                'line': {'color': '#f39c12', 'width': 2},
                'thickness': 0.75,
                'value': 50,
            },
        },
    ))

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8a90a8', family='JetBrains Mono'),
        height=height,
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig
