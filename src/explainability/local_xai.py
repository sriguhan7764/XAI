"""
Local XAI Module — CreditXAI Enterprise
SHAP Waterfall, SHAP Force Plot, Decision Plot, LIME, Multi-model comparison.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import lime
import lime.lime_tabular
import warnings
warnings.filterwarnings('ignore')

CHART_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(17,19,24,0.95)',
    font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
    title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
)
_AXIS_BASE = dict(gridcolor='#232736', zerolinecolor='#2e4a7a')
ACCENT = '#4d9de0'
DANGER = '#e74c3c'
SUCCESS = '#2ecc71'
MODEL_COLORS = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}


def shap_waterfall_plotly(shap_vals, expected_val, feature_names, feature_values,
                           model_name='Model', top_n=14, height=520):
    """
    Enterprise SHAP waterfall chart.
    Shows: base value -> each feature's contribution -> final prediction.
    """
    n = min(top_n, len(shap_vals))
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:n]

    # Build waterfall in sorted order
    sorted_idx = top_idx[np.argsort(shap_vals[top_idx])]
    sv = shap_vals[sorted_idx]
    fn = [feature_names[i] for i in sorted_idx]
    fv = [f'{feature_values[i]:.3f}' if isinstance(feature_values[i], (float, np.floating))
          else str(feature_values[i]) for i in sorted_idx]
    labels = [f'{n} = {v}' for n, v in zip(fn, fv)]

    colors = [DANGER if v > 0 else SUCCESS for v in sv]
    final_pred = expected_val + shap_vals.sum()

    fig = go.Figure()

    fig.add_trace(go.Waterfall(
        orientation='h',
        measure=['relative'] * len(sv) + ['total'],
        x=list(sv) + [None],
        y=labels + [f'f(x) = {final_pred:.4f}'],
        base=expected_val,
        connector=dict(line=dict(color='#232736', width=1)),
        decreasing=dict(marker=dict(color=SUCCESS, line=dict(color=SUCCESS, width=0.5))),
        increasing=dict(marker=dict(color=DANGER, line=dict(color=DANGER, width=0.5))),
        totals=dict(marker=dict(color=ACCENT, line=dict(color=ACCENT, width=1))),
        text=[f'{v:+.4f}' for v in sv] + [f'{final_pred:.4f}'],
        textposition='outside',
        textfont=dict(size=10, color='#8a90a8'),
    ))

    fig.add_vline(x=expected_val, line_color='#555d78', line_dash='dot', line_width=1.5,
                  annotation_text=f'E[f(x)]={expected_val:.4f}',
                  annotation_font=dict(color='#555d78', size=9))

    fig.update_layout(
        **CHART_BASE,
        title=f'SHAP Waterfall — {model_name}',
        height=height,
        margin=dict(l=200, r=80, t=55, b=50),
        showlegend=False,
    )
    fig.update_xaxes(**_AXIS_BASE, title='SHAP Value (impact on predicted P(default))')
    fig.update_yaxes(**_AXIS_BASE)
    return fig


def shap_force_plotly(shap_vals, expected_val, feature_names, model_name='Model', height=160):
    """
    Horizontal stacked bar force plot.
    Shows base value pushed right (positive SHAP) or left (negative SHAP).
    """
    final = expected_val + shap_vals.sum()

    pos_idx = np.where(shap_vals > 0)[0]
    neg_idx = np.where(shap_vals < 0)[0]

    pos_idx = pos_idx[np.argsort(shap_vals[pos_idx])[::-1]]
    neg_idx = neg_idx[np.argsort(np.abs(shap_vals[neg_idx]))[::-1]]

    fig = go.Figure()

    x_start = expected_val
    for i in pos_idx[:6]:
        fig.add_trace(go.Bar(
            x=[shap_vals[i]],
            y=['force'],
            orientation='h',
            base=[x_start],
            marker_color=DANGER,
            marker_line_color='rgba(231,76,60,0.3)',
            name=feature_names[i],
            text=feature_names[i],
            textposition='inside',
            textfont=dict(size=9, color='white'),
            showlegend=False,
        ))
        x_start += shap_vals[i]

    x_start = expected_val
    for i in neg_idx[:6]:
        x_start += shap_vals[i]
        fig.add_trace(go.Bar(
            x=[abs(shap_vals[i])],
            y=['force'],
            orientation='h',
            base=[x_start],
            marker_color=SUCCESS,
            marker_line_color='rgba(46,204,113,0.3)',
            name=feature_names[i],
            text=feature_names[i],
            textposition='inside',
            textfont=dict(size=9, color='white'),
            showlegend=False,
        ))

    fig.add_vline(x=expected_val, line_color='#555d78', line_dash='dot')
    fig.add_vline(x=final, line_color=ACCENT, line_width=2)
    fig.update_layout(
        **CHART_BASE,
        title=f'SHAP Force Plot — {model_name} | E[f(x)]={expected_val:.3f} -> f(x)={final:.3f}',
        barmode='stack',
        height=height,
        margin=dict(l=30, r=30, t=45, b=40),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Cumulative SHAP Contribution')
    fig.update_yaxes(**_AXIS_BASE, showticklabels=False)
    return fig


def shap_decision_plot(shap_vals, expected_val, feature_names, top_n=15, height=520):
    """
    Cumulative SHAP decision plot.
    Line starts at E[f(x)], each feature bends it toward f(x).
    """
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:top_n]
    ordered = top_idx[::-1]  # bottom-up

    cumvals = [expected_val]
    labels = ['Base value E[f(x)]']
    for fi in ordered:
        cumvals.append(cumvals[-1] + shap_vals[fi])
        labels.append(feature_names[fi])

    colors = [SUCCESS if shap_vals[fi] < 0 else DANGER for fi in ordered]
    colors = ['#555d78'] + colors

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=cumvals,
        y=list(range(len(cumvals))),
        mode='lines+markers',
        line=dict(color=ACCENT, width=2),
        marker=dict(color=colors, size=8, line=dict(color='#111318', width=1)),
        hovertemplate='Cumulative: %{x:.4f}<extra></extra>',
    ))

    fig.add_vline(x=0.5, line_color='#555d78', line_dash='dot', line_width=1.5,
                  annotation_text='Decision threshold',
                  annotation_font=dict(color='#555d78', size=9))

    fig.update_layout(
        **CHART_BASE,
        title='SHAP Decision Plot — Cumulative Feature Contributions',
        height=height,
        margin=dict(l=180, r=30, t=55, b=50),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Prediction')
    fig.update_yaxes(**_AXIS_BASE, tickmode='array', tickvals=list(range(len(labels))), ticktext=labels)
    return fig


def compute_lime_explanation(model, X_train_np, X_test_np, instance_idx,
                              feature_names, class_names=None):
    if class_names is None:
        class_names = ['Good Risk', 'Bad Risk']

    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train_np,
        feature_names=feature_names,
        class_names=class_names,
        mode='classification',
        kernel_width=0.25,
        random_state=42,
        verbose=False,
    )
    exp = explainer.explain_instance(
        X_test_np[instance_idx],
        model.predict_proba,
        num_features=12,
        num_samples=5000,
    )
    return exp


def lime_to_plotly(exp, feature_names, height=450):
    items = exp.as_list()
    feats = [e[0] for e in items]
    vals = [e[1] for e in items]
    colors = [DANGER if v > 0 else SUCCESS for v in vals]

    local_r2 = exp.score

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=vals,
        y=feats,
        orientation='h',
        marker=dict(color=colors, line=dict(color='rgba(0,0,0,0)', width=0)),
        text=[f'{v:+.4f}' for v in vals],
        textposition='outside',
        textfont=dict(size=10, color='#8a90a8'),
    ))
    fig.add_vline(x=0, line_color='#2e4a7a', line_width=1.5, line_dash='dash')
    fig.update_layout(
        **CHART_BASE,
        title=f'LIME Local Explanation (Local R2={local_r2:.3f})',
        height=height,
        margin=dict(l=200, r=80, t=55, b=50),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Feature Contribution to P(default)')
    fig.update_yaxes(**_AXIS_BASE)
    return fig


def multi_model_shap_comparison(models_shap_vals, expected_vals, feature_names,
                                  instance_idx, model_keys, model_names, top_n=8):
    """
    2x2 grid of waterfall charts for same instance, all models.
    """
    n_models = len(model_keys)
    rows = (n_models + 1) // 2
    cols = 2

    fig = make_subplots(
        rows=rows, cols=cols,
        subplot_titles=[model_names.get(k, k) for k in model_keys],
        horizontal_spacing=0.12, vertical_spacing=0.18,
    )

    for idx, key in enumerate(model_keys):
        row = idx // 2 + 1
        col = idx % 2 + 1
        sv = models_shap_vals[key][instance_idx]
        ev = expected_vals[key]

        top_i = np.argsort(np.abs(sv))[::-1][:top_n]
        vals = sv[top_i]
        labels = [feature_names[i] for i in top_i]
        colors = [DANGER if v > 0 else SUCCESS for v in vals]

        fig.add_trace(go.Bar(
            x=vals,
            y=labels,
            orientation='h',
            marker=dict(color=colors),
            text=[f'{v:+.3f}' for v in vals],
            textposition='outside',
            textfont=dict(size=9),
            showlegend=False,
        ), row=row, col=col)

        fig.update_xaxes(zeroline=True, zerolinecolor='#2e4a7a',
                         gridcolor='#232736', row=row, col=col)
        fig.update_yaxes(gridcolor='#232736', row=row, col=col)

    fig.update_layout(
        **CHART_BASE,
        title='Multi-Model SHAP Comparison — Same Instance',
        height=600,
        margin=dict(l=150, r=30, t=70, b=40),
    )
    return fig


def shap_agreement_score(shap_vals, lime_exp, feature_names, top_k=5):
    """
    Spearman correlation between SHAP and LIME feature rankings for one instance.
    """
    from scipy.stats import spearmanr

    shap_rank = {feature_names[i]: r+1
                 for r, i in enumerate(np.argsort(np.abs(shap_vals))[::-1])}

    lime_items = lime_exp.as_list()
    lime_rank = {}
    for r, item in enumerate(lime_items):
        # LIME feature names may have conditions like "feature <= 0.5"
        feat_name = item[0].split(' ')[0]
        # Try to match to known feature names
        for fn in feature_names:
            if fn in item[0]:
                feat_name = fn
                break
        lime_rank[feat_name] = r + 1

    common = set(list(shap_rank.keys())[:top_k]) & set(list(lime_rank.keys())[:top_k])
    agreement_pct = len(common) / top_k

    all_feats = list(set(list(shap_rank.keys())[:10]) | set(list(lime_rank.keys())[:10]))
    sr = [shap_rank.get(f, 20) for f in all_feats]
    lr = [lime_rank.get(f, 20) for f in all_feats]

    try:
        corr, _ = spearmanr(sr, lr)
    except Exception:
        corr = 0.0

    return {
        'agreement_pct': round(agreement_pct, 2),
        'spearman_corr': round(float(corr), 3),
        'common_top_k': list(common),
    }
