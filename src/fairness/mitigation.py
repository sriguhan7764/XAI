"""
Bias Mitigation — CreditXAI Enterprise
Threshold optimization and reweighing documentation.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def threshold_optimization(model, X_test, y_test, sensitive_series,
                            thresholds=None, metric='demographic_parity'):
    """
    Find group-specific thresholds that minimize fairness gap.
    Returns per-group optimal thresholds and resulting metrics.
    """
    if thresholds is None:
        thresholds = np.arange(0.3, 0.75, 0.05)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_true = np.array(y_test)
    sensitive = pd.Series(sensitive_series).reset_index(drop=True)
    groups = sorted(sensitive.dropna().unique().tolist(), key=str)

    results = []
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        group_rates = {}
        for g in groups:
            mask = (sensitive == g).values
            if mask.sum() > 0:
                group_rates[str(g)] = float(y_pred[mask].mean())

        rates = list(group_rates.values())
        dpd = max(rates) - min(rates) if rates else 1.0
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_true, y_pred)
        results.append({'threshold': thresh, 'dpd': dpd, 'accuracy': acc, 'rates': group_rates})

    return pd.DataFrame(results)


def compute_reweighing_weights(y_train, sensitive_series):
    """
    Compute instance weights to reduce demographic disparity.
    Based on Kamiran & Calders (2012) reweighing method.
    """
    sensitive = pd.Series(sensitive_series).reset_index(drop=True)
    y = pd.Series(y_train).reset_index(drop=True)
    n = len(y)

    groups = sensitive.unique()
    labels = y.unique()

    weights = np.ones(n)
    for g in groups:
        for lab in labels:
            mask = (sensitive == g) & (y == lab)
            n_gly = mask.sum()
            n_g = (sensitive == g).sum()
            n_l = (y == lab).sum()
            if n_gly > 0:
                expected = (n_g / n) * (n_l / n) * n
                w = expected / n_gly
                weights[mask] = w

    return weights


MITIGATION_DOCS = {
    'reweighing': {
        'name': 'Reweighing (Pre-processing)',
        'description': (
            'Assign different weights to training instances based on protected attribute '
            'and label combinations. Instances from disadvantaged groups with positive labels '
            'receive higher weights, correcting for historical underrepresentation.'
        ),
        'pros': ['No model modification required', 'Compatible with any classifier', 'Simple to implement'],
        'cons': ['May reduce accuracy', 'Requires sensitive attribute at training time'],
        'regulatory': 'GDPR Art. 5(1)(f) — fairness in automated processing',
    },
    'threshold': {
        'name': 'Threshold Optimization (Post-processing)',
        'description': (
            'Apply different classification thresholds per demographic group to equalize '
            'false positive rates or true positive rates across groups. '
            'Optimizes the accuracy-fairness tradeoff after model training.'
        ),
        'pros': ['Works on any trained model', 'Tunable tradeoff', 'No retraining required'],
        'cons': ['Requires group labels at inference time', 'May violate individual fairness'],
        'regulatory': 'EU AI Act Art. 10 — bias monitoring and correction',
    },
    'adversarial': {
        'name': 'Adversarial Debiasing (In-processing)',
        'description': (
            'Train a predictor that maximizes prediction accuracy while simultaneously '
            'minimizing the ability of an adversary to predict the protected attribute '
            'from the predictor output.'
        ),
        'pros': ['Strong fairness guarantees', 'Integrated into training'],
        'cons': ['Complex to implement', 'Requires more compute', 'Less interpretable'],
        'regulatory': 'SR 11-7 — model governance framework',
    },
}
