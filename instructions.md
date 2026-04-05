# CreditXAI Enterprise — Build Instructions
# Fair, Explainable & Auditable Credit Risk Intelligence Platform

---

## Overview

An enterprise-grade, research-publishable Explainable AI system for credit risk prediction.
This is NOT a course project. It matches the standard of production FinTech AI compliance
systems required under GDPR Article 22, EU AI Act, and SR 11-7 model risk guidance.

Core pillars:
  - Multi-model ML pipeline (LR, RF, XGBoost, LightGBM) with Optuna HPO
  - Deep Explainability: 8+ XAI methods with cross-model comparison
  - Fairness Auditing: 5 metrics across 3 protected attribute dimensions
  - Model Monitoring: PSI drift, KS test, Gini stability index
  - Regulatory Reporting: auto-generated audit PDF with model cards
  - Enterprise UI: dark terminal aesthetic, SVG icons, no emoji

---

## Dataset

Primary: German Credit Dataset (UCI Statlog)

Download URL:
  https://raw.githubusercontent.com/dsaks/german-credit/master/german_credit_data.csv

Place the file at: data/german_credit_data.csv

Feature reference:

  Column                 Type        Description
  Age                    numeric     Applicant age in years
  Sex                    binary      male / female
  Job                    ordinal     0=unskilled to 3=highly skilled
  Housing                categorical own / free / rent
  Saving accounts        ordinal     little / moderate / quite rich / rich
  Checking account       ordinal     little / moderate / rich
  Credit amount          numeric     Loan amount in DM
  Duration               numeric     Loan duration in months
  Purpose                categorical car, furniture, radio/TV, education, etc.
  Risk                   binary      good=0 / bad=1 — TARGET

---

## Folder Structure

  credit_risk_xai/
  |
  +-- data/
  |   +-- german_credit_data.csv          <- PLACE DATASET HERE
  |   +-- processed/                      <- auto-generated
  |
  +-- models/                             <- auto-generated
  |   +-- lr_model.pkl
  |   +-- rf_model.pkl
  |   +-- xgb_model.pkl
  |   +-- lgbm_model.pkl
  |   +-- preprocessor.pkl
  |   +-- metrics.json
  |   +-- shap_values/
  |   +-- model_cards/
  |
  +-- src/
  |   +-- __init__.py
  |   +-- data_preprocessing.py
  |   +-- model_training.py
  |   +-- explainability/
  |   |   +-- __init__.py
  |   |   +-- global_xai.py
  |   |   +-- local_xai.py
  |   |   +-- surrogate.py
  |   |   +-- counterfactual.py
  |   |   +-- interaction.py
  |   +-- fairness/
  |   |   +-- __init__.py
  |   |   +-- metrics.py
  |   |   +-- mitigation.py
  |   +-- monitoring/
  |       +-- __init__.py
  |       +-- drift.py
  |       +-- stability.py
  |
  +-- app/
  |   +-- .streamlit/config.toml
  |   +-- main.py
  |   +-- components/
  |   |   +-- layout.py
  |   |   +-- charts.py
  |   |   +-- cards.py
  |   +-- pages/
  |       +-- 01_Risk_Prediction.py
  |       +-- 02_Global_Explainability.py
  |       +-- 03_Local_Explainability.py
  |       +-- 04_Counterfactual_Analysis.py
  |       +-- 05_Surrogate_Rules.py
  |       +-- 06_Feature_Interactions.py
  |       +-- 07_Fairness_Audit.py
  |       +-- 08_Model_Comparison.py
  |       +-- 09_Drift_Monitor.py
  |       +-- 10_Regulatory_Report.py
  |
  +-- tests/
  +-- requirements.txt
  +-- Makefile
  +-- Dockerfile

---

## Setup Instructions

  # 1. Create environment
  python -m venv venv
  source venv/bin/activate

  # 2. Install dependencies
  pip install -r requirements.txt

  # 3. Place dataset
  # Download german_credit_data.csv -> put in data/

  # 4. Train all models (2-5 minutes)
  python src/model_training.py

  # 5. Launch dashboard
  streamlit run app/main.py

---

## requirements.txt

  streamlit==1.35.0
  pandas==2.2.2
  numpy==1.26.4
  scikit-learn==1.4.2
  xgboost==2.0.3
  lightgbm==4.3.0
  shap==0.45.1
  lime==0.2.0.1
  matplotlib==3.8.4
  seaborn==0.13.2
  plotly==5.22.0
  joblib==1.4.2
  scipy==1.13.0
  fairlearn==0.10.0
  imbalanced-learn==0.12.2
  optuna==3.6.1
  dice-ml==0.11
  pyarrow==16.0.0
  reportlab==4.2.0
  streamlit-option-menu==0.3.12
  altair==5.3.0
  Pillow==10.3.0
  pytest==8.2.0

---

## Build Timeline

  Day 1-2    Data pipeline, validation, EDA
  Day 3-4    4-model training, cross-validation, Optuna HPO
  Day 5      SHAP global: summary, dependence, interaction values
  Day 6      SHAP local, LIME, waterfall per instance
  Day 7      Counterfactual engine (DiCE), what-if analysis
  Day 8      Surrogate decision tree, rule extractor
  Day 9      Fairness module: 5 metrics, bias mitigation
  Day 10     Drift monitor, PSI, Gini stability
  Day 11     Streamlit UI all 10 pages
  Day 12     Regulatory PDF, tests, GitHub push
