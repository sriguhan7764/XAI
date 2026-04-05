"""
Counterfactual Analysis — CreditXAI Enterprise
DiCE wrapper with manual perturbation fallback.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def generate_counterfactuals_manual(model, instance_df, X_train, feature_names,
                                     n_cf=4, actionable_features=None,
                                     immutable_features=None, n_candidates=2000):
    """
    Manual counterfactual generation via random perturbation + optimization.
    Fallback when DiCE is not available or fails.
    """
    if immutable_features is None:
        immutable_features = ['age', 'sex_male', 'sex_female']

    actionable = [f for f in feature_names if f not in immutable_features]

    # Get current prediction
    current_pred = model.predict(instance_df)[0]
    target_pred = 1 - current_pred  # flip the class

    # Generate random perturbations from training distribution
    candidates = []
    for _ in range(n_candidates):
        cf = instance_df.copy()
        n_changes = np.random.randint(1, 5)
        changed_features = np.random.choice(actionable, size=min(n_changes, len(actionable)), replace=False)
        for feat in changed_features:
            if feat in X_train.columns:
                q_low = X_train[feat].quantile(0.1)
                q_high = X_train[feat].quantile(0.9)
                cf[feat] = np.random.uniform(q_low, q_high)
        candidates.append(cf)

    # Filter to those that flip the prediction
    valid_cfs = []
    for cf in candidates:
        pred = model.predict(cf)[0]
        if pred == target_pred:
            proba = model.predict_proba(cf)[0, 1]
            n_changed = sum(
                1 for f in actionable
                if abs(cf[f].values[0] - instance_df[f].values[0]) > 1e-6
            )
            valid_cfs.append({
                'df': cf,
                'proba': proba,
                'n_changes': n_changed,
            })

    # Sort by fewest changes, then by most confident
    valid_cfs = sorted(valid_cfs, key=lambda x: (x['n_changes'], x['proba'] if target_pred == 1 else -x['proba']))
    valid_cfs = valid_cfs[:n_cf]

    if len(valid_cfs) == 0:
        # Generate synthetic CFs by inverting key features
        for feat in actionable[:n_cf]:
            cf = instance_df.copy()
            if feat in X_train.columns:
                current_val = instance_df[feat].values[0]
                median_val = X_train[feat].median()
                cf[feat] = median_val if abs(current_val - median_val) > 1e-6 else X_train[feat].quantile(0.8)
                valid_cfs.append({'df': cf, 'proba': model.predict_proba(cf)[0, 1], 'n_changes': 1})

    return valid_cfs


def generate_counterfactuals_dice(model, instance_df, X_train, y_train,
                                   feature_names, n_cf=4,
                                   immutable_features=None):
    """Try DiCE first, fall back to manual."""
    if immutable_features is None:
        immutable_features = []

    try:
        import dice_ml

        continuous_features = [f for f in feature_names
                                if instance_df[f].dtype in [np.float64, np.float32, float]]

        data = dice_ml.Data(
            dataframe=pd.concat([X_train, y_train], axis=1),
            continuous_features=continuous_features,
            outcome_name=y_train.name if hasattr(y_train, 'name') else 'risk',
        )
        m = dice_ml.Model(model=model, backend='sklearn')
        exp = dice_ml.Dice(data, m, method='random')

        dice_exp = exp.generate_counterfactuals(
            instance_df,
            total_CFs=n_cf,
            desired_class='opposite',
            features_to_vary=[f for f in feature_names if f not in immutable_features],
        )
        return dice_exp.cf_examples_list[0].final_cfs_df, 'dice'
    except Exception:
        cfs = generate_counterfactuals_manual(
            model, instance_df, X_train, feature_names, n_cf=n_cf,
            immutable_features=immutable_features
        )
        return cfs, 'manual'


def format_cf_comparison(instance_df, cf_list, feature_names):
    """
    Build comparison DataFrame: instance vs all counterfactuals.
    Marks which features changed.
    """
    rows = []
    for feat in feature_names:
        orig_val = instance_df[feat].values[0]
        row = {'Feature': feat, 'Original': round(float(orig_val), 4)}
        for i, cf_info in enumerate(cf_list):
            cf_df = cf_info['df']
            cf_val = cf_df[feat].values[0]
            changed = abs(cf_val - orig_val) > 1e-6
            row[f'CF{i+1}'] = round(float(cf_val), 4)
            row[f'CF{i+1}_changed'] = changed
        rows.append(row)
    return pd.DataFrame(rows)


def get_actionable_suggestions(shap_vals, feature_names, current_pred,
                                 top_n=3, immutable=None):
    """
    Generate plain-language suggestions based on top negative SHAP features
    (features pushing toward bad risk that could be improved).
    """
    if immutable is None:
        immutable = ['age', 'sex_male', 'sex_female']

    if current_pred == 1:  # currently predicted bad — suggest improvements
        # Find features with highest positive SHAP (pushing toward bad)
        pos_idx = np.where(shap_vals > 0)[0]
        pos_idx = pos_idx[np.argsort(shap_vals[pos_idx])[::-1]]
        candidates = [i for i in pos_idx if feature_names[i] not in immutable][:top_n]
        direction = 'decrease'
    else:
        candidates = []
        direction = 'maintain'

    suggestions = []
    for idx in candidates:
        feat = feature_names[idx]
        shap_v = shap_vals[idx]
        suggestions.append({
            'feature': feat,
            'direction': 'Decrease' if shap_v > 0 else 'Increase',
            'shap_impact': round(float(shap_v), 4),
            'description': _feature_description(feat, direction),
        })

    return suggestions


def _feature_description(feat, direction):
    desc_map = {
        'credit_amount': 'Reduce requested credit amount',
        'duration': 'Shorten loan duration',
        'debt_to_income_proxy': 'Improve debt-to-income ratio',
        'credit_per_month': 'Lower monthly credit burden',
        'log_credit_amount': 'Request smaller credit amount',
        'saving_accounts': 'Increase savings account balance',
        'checking_account': 'Maintain adequate checking account',
        'high_credit_flag': 'Consider requesting under 5,000 credit units',
        'long_duration_flag': 'Consider loan duration under 36 months',
        'job': 'Demonstrate stable employment',
        'age': 'Non-actionable (protected attribute)',
    }
    return desc_map.get(feat, f'{direction.capitalize()} {feat.replace("_", " ")}')
