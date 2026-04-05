"""
SHAP Interaction Values — CreditXAI Enterprise
Pairwise feature interaction analysis for tree-based models.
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
)
_AXIS_BASE = dict(gridcolor='#232736', zerolinecolor='#2e4a7a')
ACCENT = '#4d9de0'


def compute_shap_interactions(model, X_test):
    """
    Compute SHAP interaction values using TreeExplainer.
    Returns (n_samples, n_features, n_features) array.
    """
    import shap
    explainer = shap.TreeExplainer(model)
    sv_interaction = explainer.shap_interaction_values(X_test)
    if isinstance(sv_interaction, list):
        sv_interaction = sv_interaction[1]
    return sv_interaction


def compute_mean_interaction_matrix(shap_interactions):
    """
    Compute mean |interaction| matrix across all samples.
    Shape: (n_features, n_features)
    """
    return np.abs(shap_interactions).mean(axis=0)


def plot_interaction_heatmap(mean_matrix, feature_names, top_n=15, height=600):
    """
    Plotly heatmap of mean |SHAP interaction| values.
    """
    # Select top features by max interaction
    max_per_feat = mean_matrix.max(axis=1)
    top_idx = np.argsort(max_per_feat)[::-1][:top_n]

    sub_matrix = mean_matrix[np.ix_(top_idx, top_idx)]
    sub_names = [feature_names[i] for i in top_idx]

    # Annotations for top 5 off-diagonal cells
    annotations = []
    flat = []
    for i in range(len(top_idx)):
        for j in range(len(top_idx)):
            if i != j:
                flat.append((i, j, sub_matrix[i, j]))
    flat_sorted = sorted(flat, key=lambda x: x[2], reverse=True)[:5]
    for i, j, val in flat_sorted:
        annotations.append(dict(
            x=sub_names[j], y=sub_names[i],
            text=f'{val:.4f}',
            font=dict(color='white', size=9, family='JetBrains Mono'),
            showarrow=False,
        ))

    fig = go.Figure(go.Heatmap(
        z=sub_matrix,
        x=sub_names,
        y=sub_names,
        colorscale=[[0, '#0a0d14'], [0.3, '#1e3a5c'], [0.7, '#2e6da4'], [1.0, '#4d9de0']],
        showscale=True,
        colorbar=dict(
            title='Mean |Interaction|',
            titlefont=dict(color='#8a90a8', size=10),
            tickfont=dict(color='#8a90a8', size=9),
        ),
        hovertemplate='%{y} x %{x}<br>Mean |Interaction|: %{z:.5f}<extra></extra>',
    ))

    fig.update_layout(
        **CHART_BASE,
        title='SHAP Interaction Heatmap — Feature Pairwise Interactions',
        height=height,
        annotations=annotations,
        margin=dict(l=160, r=30, t=55, b=120),
    )
    fig.update_xaxes(**_AXIS_BASE, tickangle=-45, tickfont=dict(size=9))
    fig.update_yaxes(**_AXIS_BASE, tickfont=dict(size=9))
    return fig


def get_top_interaction_pairs(mean_matrix, feature_names, top_n=10, shap_interactions=None):
    """
    Extract top N pairwise interaction pairs (off-diagonal).
    Returns DataFrame with Feature A, Feature B, Mean |Interaction|, Direction.
    """
    rows = []
    n = len(feature_names)
    for i in range(n):
        for j in range(i+1, n):
            val = mean_matrix[i, j]
            direction = 'N/A'
            if shap_interactions is not None:
                # Mean signed interaction
                signed = shap_interactions[:, i, j].mean()
                direction = 'Amplifying' if signed > 0 else 'Suppressing'
            rows.append({
                'Rank': 0,
                'Feature A': feature_names[i],
                'Feature B': feature_names[j],
                'Mean |Interaction|': round(float(val), 6),
                'Direction': direction,
            })

    df = pd.DataFrame(rows).sort_values('Mean |Interaction|', ascending=False).head(top_n)
    df['Rank'] = range(1, len(df)+1)
    return df[['Rank', 'Feature A', 'Feature B', 'Mean |Interaction|', 'Direction']]


def plot_interaction_dependence(shap_interactions, X_test, feat_a, feat_b, feature_names, height=430):
    """
    Scatter: Feature A value on x-axis, SHAP interaction(A,B) on y-axis,
    colored by Feature B value.
    """
    fi = feature_names.index(feat_a)
    fj = feature_names.index(feat_b)

    sv_interact = shap_interactions[:, fi, fj]
    feat_a_vals = X_test.iloc[:, fi].values if hasattr(X_test, 'iloc') else X_test[:, fi]
    feat_b_vals = X_test.iloc[:, fj].values if hasattr(X_test, 'iloc') else X_test[:, fj]
    feat_b_norm = (feat_b_vals - feat_b_vals.min()) / (feat_b_vals.max() - feat_b_vals.min() + 1e-9)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=feat_a_vals,
        y=sv_interact,
        mode='markers',
        marker=dict(
            size=5,
            color=feat_b_norm,
            colorscale=[[0, '#4d9de0'], [0.5, '#f39c12'], [1, '#e74c3c']],
            showscale=True,
            colorbar=dict(
                title=feat_b,
                titlefont=dict(color='#8a90a8', size=10),
                tickfont=dict(color='#8a90a8', size=9),
            ),
            opacity=0.75,
        ),
        hovertemplate=(
            f'{feat_a}: %{{x:.3f}}<br>'
            f'SHAP Interaction({feat_a},{feat_b}): %{{y:.5f}}<br>'
            f'{feat_b}: %{{customdata:.3f}}<extra></extra>'
        ),
        customdata=feat_b_vals,
    ))
    fig.add_hline(y=0, line_color='#2e4a7a', line_width=1.5, line_dash='dash')
    fig.update_layout(
        **CHART_BASE,
        title=f'Interaction Dependence: {feat_a} x {feat_b}',
        height=height,
    )
    fig.update_xaxes(**_AXIS_BASE, title=feat_a)
    fig.update_yaxes(**_AXIS_BASE, title=f'SHAP Interaction({feat_a}, {feat_b})')
    return fig
