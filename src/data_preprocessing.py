"""
Data Preprocessing Pipeline — CreditXAI Enterprise
Validates, cleans, engineers features, encodes, scales, splits.
Saves all artifacts for reproducibility.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer


ORDINAL_MAPS = {
    'saving_accounts': ['little', 'moderate', 'quite rich', 'rich'],
    'checking_account': ['little', 'moderate', 'rich'],
}

NUMERIC_COLS = ['age', 'credit_amount', 'duration']
CATEGORICAL_COLS = ['sex', 'housing', 'purpose']


def validate_dataset(df: pd.DataFrame) -> None:
    required = ['Age', 'Sex', 'Job', 'Housing', 'Saving accounts',
                'Checking account', 'Credit amount', 'Duration', 'Purpose', 'Risk']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.duplicated().sum() > 0:
        print(f"  Warning: {df.duplicated().sum()} duplicate rows detected. Dropping.")
    if df['Risk'].nunique() != 2:
        raise ValueError("Target 'Risk' must be binary (good/bad).")
    print(f"  Dataset validation passed: {len(df)} rows, {len(df.columns)} columns.")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize column names
    df.columns = (df.columns.str.strip()
                    .str.lower()
                    .str.replace(' ', '_')
                    .str.replace('/', '_'))

    # Drop index column if present
    if 'unnamed:_0' in df.columns:
        df = df.drop(columns=['unnamed:_0'])

    # Engineered features
    df['debt_to_income_proxy'] = df['credit_amount'] / (df['duration'] * 100 + 1e-6)
    df['log_credit_amount'] = np.log1p(df['credit_amount'])
    df['credit_per_month'] = df['credit_amount'] / (df['duration'] + 1e-6)
    df['high_credit_flag'] = (df['credit_amount'] > 5000).astype(int)
    df['long_duration_flag'] = (df['duration'] > 36).astype(int)

    return df


def preprocess(data_path: str = 'data/german_credit_data.csv',
               save_path: str = 'models/',
               processed_path: str = 'data/processed/') -> tuple:

    os.makedirs(save_path, exist_ok=True)
    os.makedirs(processed_path, exist_ok=True)

    print("[1/6] Loading dataset...")
    df = pd.read_csv(data_path)
    validate_dataset(df)
    df = df.drop_duplicates()

    print("[2/6] Engineering features...")
    df = engineer_features(df)

    # Save raw df for fairness analysis (needs original Age, Sex)
    df_raw = df.copy()

    print("[3/6] Encoding target...")
    df['risk'] = (df['risk'].str.lower() == 'bad').astype(int)

    print("[4/6] Encoding features...")
    # Fill missing ordinals with 'little' (most common baseline)
    for col in ['saving_accounts', 'checking_account']:
        df[col] = df[col].fillna('little')

    # Ordinal encode saving/checking accounts
    for col, cats in ORDINAL_MAPS.items():
        enc = OrdinalEncoder(categories=[cats],
                             handle_unknown='use_encoded_value',
                             unknown_value=-1)
        df[col] = enc.fit_transform(df[[col]])

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=['sex', 'housing', 'purpose'], drop_first=True)

    # Convert booleans
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Feature list after encoding
    all_numeric = NUMERIC_COLS + [
        'debt_to_income_proxy', 'log_credit_amount',
        'credit_per_month', 'high_credit_flag', 'long_duration_flag',
        'saving_accounts', 'checking_account', 'job'
    ]
    X = df.drop('risk', axis=1)
    y = df['risk']
    feature_names = X.columns.tolist()

    print("[5/6] Scaling numeric features...")
    scaler = StandardScaler()
    scale_cols = [c for c in all_numeric if c in X.columns]
    X[scale_cols] = scaler.fit_transform(X[scale_cols])

    print("[6/6] Splitting train/test (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    df_raw_train = df_raw.loc[X_train.index]
    df_raw_test = df_raw.loc[X_test.index]

    # Save all artifacts
    artifacts = {
        'feature_names': feature_names,
        'scaler': scaler,
        'scale_cols': scale_cols,
        'ordinal_maps': ORDINAL_MAPS,
    }
    joblib.dump(artifacts, os.path.join(save_path, 'preprocessor.pkl'))

    X_train.to_parquet(os.path.join(processed_path, 'X_train.parquet'))
    X_test.to_parquet(os.path.join(processed_path, 'X_test.parquet'))
    y_train.to_frame().to_parquet(os.path.join(processed_path, 'y_train.parquet'))
    y_test.to_frame().to_parquet(os.path.join(processed_path, 'y_test.parquet'))
    df_raw_test.to_parquet(os.path.join(processed_path, 'df_raw_test.parquet'))

    with open(os.path.join(processed_path, 'feature_names.json'), 'w') as f:
        json.dump(feature_names, f)

    print(f"\nPreprocessing complete.")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"  Features: {len(feature_names)}")
    print(f"  Class balance (train): {dict(y_train.value_counts())}")

    return X_train, X_test, y_train, y_test, feature_names, df_raw_test
