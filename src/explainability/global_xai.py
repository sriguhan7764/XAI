"""
Global XAI Module — CreditXAI Enterprise
Feature Importance, SHAP Summary, PDP, ICE, SHAP Dependence,
Feature Ranking Comparison across all models.
"""

import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.inspection import partial_dependence
import warnings
warnings.filterwarnings('ignore')

# Enterprise chart config
CHART_BASE = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(17,19,24,0.95)',
    font=dict(color='#8a90a8', family='JetBrains Mono', size=11),
    title_font=dict(color='#e8eaf0', family='DM Mono', size=14),
)
_AXIS_BASE = dict(gridcolor='#232736', zerolinecolor='#2e4a7a', linecolor='#232736')
ACCENT = '#4d9de0'
SUCCESS = '#2ecc71'
DANGER = '#e74c3c'
WARNING = '#f39c12'
MODEL_COLORS = {'lr': '#4d9de0', 'rf': '#2ecc71', 'xgb': '#f39c12', 'lgbm': '#9b59b6'}


def get_feature_importance(model, feature_names, model_type):
    if model_type in ['rf', 'xgb', 'lgbm']:
        imp = model.feature_importances_
    elif model_type == 'lr':
        imp = np.abs(model.coef_[0])
    else:
        imp = np.zeros(len(feature_names))
    # Normalize
    total = imp.sum()
    if total > 0:
        imp = imp / total
    return pd.DataFrame({'feature': feature_names, 'importance': imp}).sort_values('importance', ascending=False)


def plot_feature_importance(imp_df, model_name, top_n=15, height=500):
    df = imp_df.head(top_n).sort_values('importance')
    bar_colors = [f'rgba(77,157,224,{0.4 + 0.6*v/df.importance.max()})' for v in df.importance]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df['importance'],
        y=df['feature'],
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color=ACCENT, width=0.5)),
        text=[f'{v:.4f}' for v in df['importance']],
        textposition='outside',
        textfont=dict(color='#8a90a8', size=10, family='JetBrains Mono'),
    ))
    fig.update_layout(
        **CHART_BASE,
        title=f'Feature Importance — {model_name}',
        height=height,
        margin=dict(l=160, r=60, t=55, b=50),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Normalized Importance')
    fig.update_yaxes(**_AXIS_BASE)
    return fig


def plot_feature_ranking_comparison(models_dict, feature_names):
    """Cross-model feature ranking comparison using Borda count."""
    rankings = {}
    for key, model in models_dict.items():
        imp_df = get_feature_importance(model, feature_names, key)
        rank_map = {row.feature: i+1 for i, row in enumerate(imp_df.itertuples())}
        rankings[key] = rank_map

    # Borda count: lower rank number = more important
    n = len(feature_names)
    borda = {f: 0 for f in feature_names}
    for key, rank_map in rankings.items():
        for f, r in rank_map.items():
            borda[f] += (n - r)

    df_rows = []
    for feat in feature_names:
        row = {'Feature': feat, 'Consensus (Borda)': borda[feat]}
        for key in models_dict:
            row[key.upper()] = rankings[key].get(feat, n)
        df_rows.append(row)

    df = pd.DataFrame(df_rows).sort_values('Consensus (Borda)', ascending=False).head(15)
    df['Consensus Rank'] = range(1, len(df)+1)

    return df


def plot_shap_beeswarm(shap_values, X_test, feature_names, model_name, top_n=15):
    """
    Plotly beeswarm-style SHAP summary plot.
    x = SHAP value, y = feature (jittered), color = feature value magnitude
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]

    fig = go.Figure()

    for rank, fi in enumerate(reversed(top_idx)):
        sv = shap_values[:, fi]
        fv = X_test.iloc[:, fi].values if hasattr(X_test, 'iloc') else X_test[:, fi]
        fv_norm = (fv - fv.min()) / (fv.max() - fv.min() + 1e-9)
        jitter = np.random.uniform(-0.3, 0.3, size=len(sv))

        fig.add_trace(go.Scatter(
            x=sv,
            y=[rank + jitter[i] for i in range(len(sv))],
            mode='markers',
            marker=dict(
                size=4,
                color=fv_norm,
                colorscale=[[0, '#4d9de0'], [0.5, '#f39c12'], [1, '#e74c3c']],
                opacity=0.7,
                showscale=(rank == 0),
                colorbar=dict(
                    title='Feature Value',
                    titlefont=dict(color='#8a90a8', size=10),
                    tickfont=dict(color='#8a90a8', size=9),
                    len=0.6, y=0.5,
                ) if rank == 0 else None,
            ),
            name=feature_names[fi],
            showlegend=False,
            hovertemplate=(
                f'<b>{feature_names[fi]}</b><br>'
                'SHAP: %{x:.4f}<br>'
                'Feature value: %{customdata:.3f}<extra></extra>'
            ),
            customdata=fv,
        ))

    ticklabels = [feature_names[fi] for fi in reversed(top_idx)]
    fig.add_vline(x=0, line_color='#2e4a7a', line_width=1.5, line_dash='dash')

    fig.update_layout(
        **CHART_BASE,
        title=f'SHAP Summary — {model_name}',
        height=600,
        margin=dict(l=160, r=80, t=55, b=50),
    )
    fig.update_xaxes(**_AXIS_BASE, title='SHAP Value (impact on model output)')
    fig.update_yaxes(**_AXIS_BASE, tickmode='array', tickvals=list(range(top_n)), ticktext=ticklabels)
    return fig


def plot_shap_mean_bar(shap_values, feature_names, model_name, top_n=15):
    mean_abs = np.abs(shap_values).mean(axis=0)
    std_abs = np.abs(shap_values).std(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]

    feats = [feature_names[i] for i in reversed(top_idx)]
    vals = mean_abs[list(reversed(top_idx))]
    errs = std_abs[list(reversed(top_idx))]

    bar_colors = [f'rgba(77,157,224,{0.35 + 0.65*v/vals.max()})' for v in vals]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=vals,
        y=feats,
        orientation='h',
        marker=dict(color=bar_colors, line=dict(color=ACCENT, width=0.5)),
        error_x=dict(array=errs, color='#555d78', thickness=1.2, width=4),
        text=[f'{v:.4f}' for v in vals],
        textposition='outside',
        textfont=dict(color='#8a90a8', size=10),
    ))
    fig.add_vline(x=0, line_color='#2e4a7a', line_dash='dash')
    fig.update_layout(
        **CHART_BASE,
        title=f'Mean |SHAP| with Std Dev — {model_name}',
        height=500,
        margin=dict(l=160, r=80, t=55, b=50),
    )
    fig.update_xaxes(**_AXIS_BASE, title='Mean |SHAP Value|')
    fig.update_yaxes(**_AXIS_BASE)
    return fig


def plot_pdp_ice(model, X_train, feature_name, feature_names, n_ice=80, height=450):
    fi = feature_names.index(feature_name)

    # PDP
    pdp_result = partial_dependence(model, X_train, [fi], grid_resolution=80)
    grid = pdp_result['grid_values'][0]
    avg_preds = pdp_result['average'][0]

    # ICE — sample individual predictions
    sample_idx = np.random.choice(len(X_train), min(n_ice, len(X_train)), replace=False)
    X_sample = X_train.iloc[sample_idx] if hasattr(X_train, 'iloc') else X_train[sample_idx]

    fig = go.Figure()

    # ICE lines
    for i in range(len(X_sample)):
        x_row = X_sample.iloc[[i]].copy() if hasattr(X_sample, 'iloc') else pd.DataFrame([X_sample[i]], columns=feature_names)
        preds = []
        for gv in grid:
            x_mod = x_row.copy()
            x_mod.iloc[0, fi] = gv
            preds.append(model.predict_proba(x_mod)[0, 1])
        fig.add_trace(go.Scatter(
            x=grid, y=preds,
            mode='lines',
            line=dict(color='rgba(77,157,224,0.12)', width=1),
            showlegend=False,
            hoverinfo='skip',
        ))

    # PDP mean line
    fig.add_trace(go.Scatter(
        x=grid, y=avg_preds,
        mode='lines',
        line=dict(color=ACCENT, width=3),
        name='PDP (mean)',
        hovertemplate=f'{feature_name}: %{{x:.3f}}<br>Avg Predicted P(bad): %{{y:.4f}}<extra></extra>',
    ))

    fig.add_hline(y=0.5, line_color='#555d78', line_dash='dot', line_width=1)
    fig.update_layout(
        **CHART_BASE,
        title=f'PDP + ICE — {feature_name}',
        height=height,
    )
    fig.update_xaxes(**_AXIS_BASE, title=feature_name)
    fig.update_yaxes(**_AXIS_BASE, title='Predicted P(Default)')
    return fig


def plot_shap_dependence(shap_values, X_test, feature_name, interaction_feature, feature_names):
    fi = feature_names.index(feature_name)
    ii = feature_names.index(interaction_feature)

    sv = shap_values[:, fi]
    fv = X_test.iloc[:, fi].values if hasattr(X_test, 'iloc') else X_test[:, fi]
    iv = X_test.iloc[:, ii].values if hasattr(X_test, 'iloc') else X_test[:, ii]
    iv_norm = (iv - iv.min()) / (iv.max() - iv.min() + 1e-9)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fv, y=sv,
        mode='markers',
        marker=dict(
            size=5,
            color=iv_norm,
            colorscale=[[0, '#4d9de0'], [1, '#e74c3c']],
            showscale=True,
            colorbar=dict(title=interaction_feature, titlefont=dict(color='#8a90a8', size=10),
                          tickfont=dict(color='#8a90a8', size=9)),
            opacity=0.75,
        ),
        hovertemplate=(
            f'{feature_name}: %{{x:.3f}}<br>'
            f'SHAP({feature_name}): %{{y:.4f}}<br>'
            f'{interaction_feature}: %{{customdata:.3f}}<extra></extra>'
        ),
        customdata=iv,
    ))
    fig.add_hline(y=0, line_color='#2e4a7a', line_width=1.5, line_dash='dash')
    fig.update_layout(
        **CHART_BASE,
        title=f'SHAP Dependence: {feature_name} (colored by {interaction_feature})',
        height=430,
    )
    fig.update_xaxes(**_AXIS_BASE, title=feature_name)
    fig.update_yaxes(**_AXIS_BASE, title=f'SHAP({feature_name})')
    return fig
