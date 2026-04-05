"""
Fairness Metrics — CreditXAI Enterprise
5 metrics: Demographic Parity, Equal Opportunity, Equalized Odds,
           Disparate Impact, Predictive Parity.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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

FAIR_THRESHOLDS = {
    'demographic_parity': 0.10,
    'equal_opportunity': 0.10,
    'equalized_odds_tpr': 0.10,
    'equalized_odds_fpr': 0.10,
    'disparate_impact': 0.80,
    'predictive_parity': 0.10,
}

PROTECTED_ATTRIBUTES = {
    'age_group': {
        'label': 'Age Group',
        'derive': lambda df: pd.cut(df['age'], bins=[0, 30, 50, 120],
                                    labels=['<30 Young', '30-50 Mid', '>50 Senior']),
    },
    'sex': {
        'label': 'Sex',
        'derive': lambda df: df['sex'],
    },
    'job_level': {
        'label': 'Employment Level',
        'derive': lambda df: pd.cut(df['job'], bins=[-1, 1, 3],
                                    labels=['Unskilled (0-1)', 'Skilled (2-3)']),
    },
}


def _safe_tpr(y_true, y_pred, mask):
    sub_true = y_true[mask]
    sub_pred = y_pred[mask]
    pos = (sub_true == 1)
    if pos.sum() == 0:
        return None
    return float((sub_pred[pos] == 1).sum() / pos.sum())


def _safe_fpr(y_true, y_pred, mask):
    sub_true = y_true[mask]
    sub_pred = y_pred[mask]
    neg = (sub_true == 0)
    if neg.sum() == 0:
        return None
    return float((sub_pred[neg] == 1).sum() / neg.sum())


def _safe_ppv(y_true, y_pred, mask):
    sub_pred = y_pred[mask]
    predicted_pos = (sub_pred == 1)
    if predicted_pos.sum() == 0:
        return None
    sub_true = y_true[mask]
    return float((sub_true[predicted_pos] == 1).sum() / predicted_pos.sum())


def compute_all_fairness_metrics(y_true, y_pred, sensitive_series):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    sensitive = pd.Series(sensitive_series).reset_index(drop=True)
    groups = sorted(sensitive.dropna().unique().tolist(), key=str)

    group_metrics = {}
    for g in groups:
        mask = (sensitive == g).values
        n = mask.sum()
        if n == 0:
            continue
        approval_rate = y_pred[mask].mean()
        tpr = _safe_tpr(y_true, y_pred, mask)
        fpr = _safe_fpr(y_true, y_pred, mask)
        ppv = _safe_ppv(y_true, y_pred, mask)
        group_metrics[str(g)] = {
            'n': int(n),
            'approval_rate': round(float(approval_rate), 4),
            'tpr': round(tpr, 4) if tpr is not None else None,
            'fpr': round(fpr, 4) if fpr is not None else None,
            'ppv': round(ppv, 4) if ppv is not None else None,
        }

    rates = [v['approval_rate'] for v in group_metrics.values()]
    tprs = [v['tpr'] for v in group_metrics.values() if v['tpr'] is not None]
    fprs = [v['fpr'] for v in group_metrics.values() if v['fpr'] is not None]
    ppvs = [v['ppv'] for v in group_metrics.values() if v['ppv'] is not None]

    dpd = round(max(rates) - min(rates), 4) if rates else None
    eod = round(max(tprs) - min(tprs), 4) if len(tprs) >= 2 else None
    eod_fpr = round(max(fprs) - min(fprs), 4) if len(fprs) >= 2 else None
    dir_ = round(min(rates) / max(rates), 4) if rates and max(rates) > 0 else None
    ppd = round(max(ppvs) - min(ppvs), 4) if len(ppvs) >= 2 else None

    return {
        'groups': group_metrics,
        'demographic_parity_diff': dpd,
        'equal_opportunity_diff': eod,
        'equalized_odds_tpr_diff': eod,
        'equalized_odds_fpr_diff': eod_fpr,
        'disparate_impact_ratio': dir_,
        'predictive_parity_diff': ppd,
        'fairness_flags': {
            'demographic_parity': dpd is not None and dpd < FAIR_THRESHOLDS['demographic_parity'],
            'equal_opportunity': eod is not None and eod < FAIR_THRESHOLDS['equal_opportunity'],
            'equalized_odds': (eod is not None and eod_fpr is not None and
                               eod < FAIR_THRESHOLDS['equalized_odds_tpr'] and
                               eod_fpr < FAIR_THRESHOLDS['equalized_odds_fpr']),
            'disparate_impact': dir_ is not None and dir_ >= FAIR_THRESHOLDS['disparate_impact'],
            'predictive_parity': ppd is not None and ppd < FAIR_THRESHOLDS['predictive_parity'],
        }
    }


def compute_full_fairness_report(model, X_test, y_test, df_raw_test):
    y_pred = model.predict(X_test)
    y_true = np.array(y_test)
    df_raw = df_raw_test.reset_index(drop=True)

    report = {}
    for attr_key, attr_info in PROTECTED_ATTRIBUTES.items():
        try:
            sensitive = attr_info['derive'](df_raw)
            report[attr_key] = {
                'label': attr_info['label'],
                'metrics': compute_all_fairness_metrics(y_true, y_pred, sensitive),
            }
        except Exception as e:
            report[attr_key] = {'label': attr_info['label'], 'error': str(e)}

    return report


def plot_fairness_grouped_bars(fairness_result, metric_key='approval_rate',
                                metric_label='Approval Rate', title=''):
    groups = list(fairness_result['groups'].keys())
    values = [fairness_result['groups'][g][metric_key] for g in groups
              if fairness_result['groups'][g].get(metric_key) is not None]
    groups_valid = [g for g in groups
                    if fairness_result['groups'][g].get(metric_key) is not None]

    colors = ['#4d9de0', '#2ecc71', '#f39c12', '#9b59b6'][:len(groups_valid)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=groups_valid,
        y=values,
        marker=dict(color=colors, line=dict(color='rgba(0,0,0,0)')),
        text=[f'{v:.1%}' for v in values],
        textposition='outside',
        textfont=dict(color='#e8eaf0', size=12, family='JetBrains Mono'),
        width=0.5,
    ))
    if values:
        mean_val = np.mean(values)
        fig.add_hline(y=mean_val, line_color='#555d78', line_dash='dot',
                      annotation_text=f'Mean: {mean_val:.1%}',
                      annotation_font=dict(color='#555d78', size=9))

    fig.update_layout(
        **CHART_BASE,
        title=title or f'{metric_label} by Group',
        yaxis_title=metric_label,
        yaxis_tickformat='.0%',
        height=380,
    )
    return fig


def plot_tpr_fpr_grouped(fairness_result, title='TPR and FPR by Group'):
    """Side-by-side TPR and FPR bar chart."""
    groups = list(fairness_result['groups'].keys())
    tprs = [fairness_result['groups'][g].get('tpr', 0) or 0 for g in groups]
    fprs = [fairness_result['groups'][g].get('fpr', 0) or 0 for g in groups]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='TPR (True Positive Rate)',
        x=groups,
        y=tprs,
        marker_color='#2ecc71',
        text=[f'{v:.1%}' for v in tprs],
        textposition='outside',
        textfont=dict(color='#e8eaf0', size=10),
    ))
    fig.add_trace(go.Bar(
        name='FPR (False Positive Rate)',
        x=groups,
        y=fprs,
        marker_color='#e74c3c',
        text=[f'{v:.1%}' for v in fprs],
        textposition='outside',
        textfont=dict(color='#e8eaf0', size=10),
    ))
    fig.update_layout(
        **CHART_BASE,
        title=title,
        barmode='group',
        yaxis_title='Rate',
        yaxis_tickformat='.0%',
        height=380,
        legend=dict(font=dict(color='#8a90a8', size=10)),
    )
    return fig


def plot_cross_model_fairness_matrix(models_dict, X_test, y_test, df_raw_test):
    """
    Heatmap: rows=models, columns=protected attributes, cells=DPD value.
    """
    model_keys = list(models_dict.keys())
    attr_keys = list(PROTECTED_ATTRIBUTES.keys())
    attr_labels = [PROTECTED_ATTRIBUTES[k]['label'] for k in attr_keys]
    model_labels = [k.upper() for k in model_keys]

    matrix = np.zeros((len(model_keys), len(attr_keys)))
    for i, (mk, model) in enumerate(models_dict.items()):
        report = compute_full_fairness_report(model, X_test, y_test, df_raw_test)
        for j, ak in enumerate(attr_keys):
            if 'metrics' in report.get(ak, {}):
                dpd = report[ak]['metrics'].get('demographic_parity_diff')
                matrix[i, j] = dpd if dpd is not None else np.nan

    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=attr_labels,
        y=model_labels,
        colorscale=[[0, '#2ecc71'], [0.1, '#f39c12'], [0.25, '#e74c3c'], [1, '#8b0000']],
        zmin=0, zmax=0.3,
        text=[[f'{v:.3f}' if not np.isnan(v) else 'N/A' for v in row] for row in matrix],
        texttemplate='%{text}',
        textfont=dict(color='white', size=11, family='JetBrains Mono'),
        showscale=True,
        colorbar=dict(
            title='DPD', titlefont=dict(color='#8a90a8', size=10),
            tickfont=dict(color='#8a90a8', size=9),
        ),
    ))
    fig.update_layout(
        **CHART_BASE,
        title='Demographic Parity Difference — Cross-Model Fairness Matrix',
        xaxis_title='Protected Attribute',
        yaxis_title='Model',
        height=320,
    )
    return fig
