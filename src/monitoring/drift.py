"""
Model/Data Drift Monitoring — CreditXAI Enterprise
Population Stability Index (PSI), KS Test, Calibration Drift.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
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


def compute_psi(expected, actual, buckets=10):
    """
    Population Stability Index.
    PSI < 0.10: stable | 0.10-0.25: monitor | > 0.25: retrain
    """
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())
    bins = np.linspace(min_val, max_val, buckets + 1)
    bins[0] -= 1e-9
    bins[-1] += 1e-9

    exp_counts, _ = np.histogram(expected, bins=bins)
    act_counts, _ = np.histogram(actual, bins=bins)

    exp_pct = exp_counts / len(expected)
    act_pct = act_counts / len(actual)

    exp_pct = np.where(exp_pct == 0, 1e-6, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-6, act_pct)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return round(float(psi), 5)


def compute_ks_test(train_series, test_series):
    stat, pval = ks_2samp(train_series, test_series)
    return {'ks_statistic': round(float(stat), 4), 'p_value': round(float(pval), 4),
            'pass': bool(pval > 0.05)}


def full_drift_report(X_train, X_test, feature_names):
    results = []
    for feat in feature_names:
        if feat not in X_train.columns:
            continue
        tr = X_train[feat].dropna().values
        te = X_test[feat].dropna().values
        psi = compute_psi(tr, te)
        ks = compute_ks_test(tr, te)
        status = 'OK' if psi < 0.10 else ('WARNING' if psi < 0.25 else 'CRITICAL')
        results.append({
            'feature': feat,
            'psi': psi,
            'ks_statistic': ks['ks_statistic'],
            'ks_p_value': ks['p_value'],
            'ks_pass': ks['pass'],
            'status': status,
        })
    return pd.DataFrame(results).sort_values('psi', ascending=False)


def plot_psi_table_fig(drift_df):
    colors_status = {'OK': '#2ecc71', 'WARNING': '#f39c12', 'CRITICAL': '#e74c3c'}
    row_colors = [colors_status.get(s, '#8a90a8') for s in drift_df['status']]

    fig = go.Figure(go.Table(
        header=dict(
            values=['<b>Feature</b>', '<b>PSI</b>', '<b>KS Stat</b>', '<b>KS p-val</b>', '<b>Status</b>'],
            fill_color='#1a1d26',
            font=dict(color='#e8eaf0', size=11, family='DM Mono'),
            align=['left', 'right', 'right', 'right', 'center'],
            height=32,
        ),
        cells=dict(
            values=[
                drift_df['feature'].tolist(),
                [f'{v:.4f}' for v in drift_df['psi']],
                [f'{v:.4f}' for v in drift_df['ks_statistic']],
                [f'{v:.4f}' for v in drift_df['ks_p_value']],
                drift_df['status'].tolist(),
            ],
            fill_color=[['#111318' if i % 2 == 0 else '#0d0f14'
                         for i in range(len(drift_df))]],
            font=dict(color=['#e8eaf0'] * 4 + [row_colors], size=10, family='JetBrains Mono'),
            align=['left', 'right', 'right', 'right', 'center'],
            height=28,
        ),
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=10, b=0),
        height=min(600, 60 + 28 * len(drift_df)),
    )
    return fig


def plot_distribution_comparison(train_series, test_series, feature_name, height=360):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=train_series, name='Train',
        marker_color='rgba(77,157,224,0.6)',
        nbinsx=30, opacity=0.8,
    ))
    fig.add_trace(go.Histogram(
        x=test_series, name='Test',
        marker_color='rgba(231,76,60,0.6)',
        nbinsx=30, opacity=0.8,
    ))
    fig.update_layout(
        **CHART_BASE,
        barmode='overlay',
        title=f'Distribution Comparison — {feature_name}',
        xaxis_title=feature_name,
        yaxis_title='Count',
        height=height,
        legend=dict(font=dict(color='#8a90a8')),
    )
    return fig


def plot_calibration_comparison(models_dict, X_test, y_test, height=420):
    """Calibration curves (reliability diagrams) for all models."""
    from sklearn.calibration import calibration_curve

    CHART_BASE_LOCAL = dict(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(17,19,24,0.95)',
        font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
        title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
        xaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a'),
        yaxis=dict(gridcolor='#232736', zerolinecolor='#2e4a7a'),
        margin=dict(l=60, r=20, t=55, b=50),
    )

    colors = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}
    names = {'lr': 'Logistic Reg.', 'rf': 'Random Forest', 'xgb': 'XGBoost', 'lgbm': 'LightGBM'}

    fig = go.Figure()

    # Perfect calibration diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        line=dict(color='#555d78', width=1.5, dash='dot'),
        name='Perfect Calibration',
    ))

    y_true = np.array(y_test)
    for key, model in models_dict.items():
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=10)
            fig.add_trace(go.Scatter(
                x=mean_pred, y=frac_pos,
                mode='lines+markers',
                name=names.get(key, key),
                line=dict(color=colors.get(key, '#8a90a8'), width=2),
                marker=dict(size=5),
            ))
        except Exception:
            pass

    fig.update_layout(
        **CHART_BASE_LOCAL,
        title='Calibration Curves — Reliability Diagrams',
        xaxis_title='Mean Predicted Probability',
        yaxis_title='Fraction of Positives',
        height=height,
        legend=dict(font=dict(color='#8a90a8', size=10)),
    )
    return fig
