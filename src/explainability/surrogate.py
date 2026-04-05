"""
Surrogate Model — CreditXAI Enterprise
Decision Tree to mimic black-box models.
Rule extraction, fidelity scoring, tree statistics.
"""

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, _tree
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
ACCENT = '#4d9de0'
SUCCESS = '#2ecc71'
DANGER = '#e74c3c'


def train_surrogate(model, X_train, max_depth=5, min_samples_leaf=10):
    pseudo_labels = model.predict(X_train)
    surrogate = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    surrogate.fit(X_train, pseudo_labels)

    fidelity = (surrogate.predict(X_train) == pseudo_labels).mean()

    return surrogate, fidelity


def extract_rules(tree, feature_names, class_names=None, min_confidence=0.6):
    """
    Extract human-readable if-then rules from a fitted DecisionTreeClassifier.
    """
    if class_names is None:
        class_names = ['Good Risk', 'Bad Risk']

    tree_ = tree.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else 'undefined'
        for i in tree_.feature
    ]
    n_samples_total = tree_.n_node_samples[0]
    rules = []

    def recurse(node, conditions):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            recurse(tree_.children_left[node], conditions + [f'{name} <= {threshold:.3f}'])
            recurse(tree_.children_right[node], conditions + [f'{name} > {threshold:.3f}'])
        else:
            values = tree_.value[node][0]
            total = values.sum()
            pred_class_idx = np.argmax(values)
            confidence = values[pred_class_idx] / total
            support = total / n_samples_total

            if confidence >= min_confidence and len(conditions) > 0:
                rules.append({
                    'conditions': conditions,
                    'predicted_class': class_names[pred_class_idx],
                    'confidence': round(float(confidence), 4),
                    'support': round(float(support), 4),
                    'n_samples': int(total),
                    'depth': len(conditions),
                })

    recurse(0, [])
    return sorted(rules, key=lambda x: x['confidence'], reverse=True)


def rules_to_dataframe(rules):
    rows = []
    for i, rule in enumerate(rules[:20]):
        cond_str = ' AND\n'.join(rule['conditions'])
        rows.append({
            'Rule': f'Rule {i+1}',
            'Conditions': cond_str,
            'Prediction': rule['predicted_class'],
            'Confidence': f"{rule['confidence']:.1%}",
            'Support': f"{rule['support']:.1%}",
            'Samples': rule['n_samples'],
            'Depth': rule['depth'],
        })
    return pd.DataFrame(rows)


def get_instance_rule_path(surrogate, X_instance, feature_names, class_names=None):
    """Get the decision path for a specific instance through the surrogate."""
    if class_names is None:
        class_names = ['Good Risk', 'Bad Risk']

    tree_ = surrogate.tree_
    feature_name_map = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else None
        for i in tree_.feature
    ]

    node_indicator = surrogate.decision_path(X_instance)
    leaf_id = surrogate.apply(X_instance)

    node_ids = node_indicator.indices[
        node_indicator.indptr[0]:node_indicator.indptr[1]
    ]

    path_steps = []
    for node_id in node_ids:
        if tree_.feature[node_id] == _tree.TREE_UNDEFINED:
            values = tree_.value[node_id][0]
            pred_idx = np.argmax(values)
            path_steps.append({
                'type': 'leaf',
                'node_id': int(node_id),
                'decision': f'PREDICT: {class_names[pred_idx]}',
                'samples': int(tree_.n_node_samples[node_id]),
                'confidence': float(values[pred_idx] / values.sum()),
                'class': class_names[pred_idx],
            })
        else:
            fname = feature_name_map[node_id]
            threshold = tree_.threshold[node_id]
            x_val = X_instance.iloc[0, tree_.feature[node_id]] if hasattr(X_instance, 'iloc') else X_instance[0, tree_.feature[node_id]]
            went_left = x_val <= threshold
            direction = '<=' if went_left else '>'
            path_steps.append({
                'type': 'split',
                'node_id': int(node_id),
                'feature': fname,
                'threshold': round(float(threshold), 4),
                'actual_value': round(float(x_val), 4),
                'direction': direction,
                'decision': f'{fname} = {x_val:.3f} {direction} {threshold:.3f}',
                'samples': int(tree_.n_node_samples[node_id]),
            })

    return path_steps


def surrogate_stats(surrogate, X_train, y_train, pseudo_labels):
    return {
        'n_leaves': int(surrogate.get_n_leaves()),
        'max_depth': int(surrogate.get_depth()),
        'n_nodes': int(surrogate.tree_.node_count),
        'fidelity': round((surrogate.predict(X_train) == pseudo_labels).mean(), 4),
        'accuracy': round((surrogate.predict(X_train) == y_train).mean(), 4),
    }


def build_tree_sunburst(surrogate, feature_names, class_names=None):
    """Build a Plotly sunburst chart representing the surrogate tree structure."""
    if class_names is None:
        class_names = ['Good Risk', 'Bad Risk']

    tree_ = surrogate.tree_
    feature_name_map = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else None
        for i in tree_.feature
    ]

    ids = []
    labels = []
    parents = []
    values = []
    colors = []

    def traverse(node, parent_id):
        node_id = f'node_{node}'
        n_samples = int(tree_.n_node_samples[node])

        if tree_.feature[node] == _tree.TREE_UNDEFINED:
            # Leaf node
            vals = tree_.value[node][0]
            pred_idx = np.argmax(vals)
            pred_class = class_names[pred_idx]
            conf = vals[pred_idx] / vals.sum()
            label = f'{pred_class}<br>{conf:.0%}'
            color = SUCCESS if pred_idx == 0 else DANGER
        else:
            fname = feature_name_map[node]
            threshold = tree_.threshold[node]
            label = f'{fname}<br><= {threshold:.2f}'
            color = ACCENT

        ids.append(node_id)
        labels.append(label)
        parents.append(parent_id)
        values.append(n_samples)
        colors.append(color)

        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            traverse(tree_.children_left[node], node_id)
            traverse(tree_.children_right[node], node_id)

    traverse(0, '')

    fig = go.Figure(go.Sunburst(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        marker=dict(colors=colors, line=dict(color='#111318', width=1)),
        textfont=dict(family='JetBrains Mono', size=9, color='white'),
        hovertemplate='<b>%{label}</b><br>Samples: %{value}<extra></extra>',
        branchvalues='total',
    ))
    fig.update_layout(
        **CHART_BASE,
        title='Surrogate Tree Structure',
        height=500,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig
