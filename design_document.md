# Design Document — CreditXAI Enterprise
# Fair, Explainable & Auditable Credit Risk Intelligence Platform

---

## 1. System Philosophy

This system is built around three regulatory-grade principles:

  Transparency     Every prediction must be fully explainable to a non-technical
                   decision-maker using at least 3 independent XAI methods.

  Fairness         No protected group may face statistically significant disparate
                   impact in approval rates or error rates without documented justification.

  Auditability     All model decisions, explanations, and fairness assessments must
                   be exportable in a format suitable for regulatory submission.

---

## 2. Architecture

  +---------------------------------------------------------------+
  |                    BROWSER / STREAMLIT UI                     |
  |   10 pages: Predict, XAI Global, XAI Local, Counterfactual,  |
  |   Surrogate, Interactions, Fairness, Comparison, Drift, Report|
  +---------------------------+-----------------------------------+
                              |
  +---------------------------v-----------------------------------+
  |                      APP LAYER (app/)                         |
  |  components/layout.py  charts.py  cards.py                   |
  +-----+-----------+-----------+----------+--------------------+--+
        |           |           |          |                    |
  +-----v-+  +------v--+  +----v---+  +---v------+  +---------v--+
  |global |  | local   |  |counter |  |surrogate |  |fairness    |
  |xai.py |  |xai.py   |  |factual |  |.py       |  |metrics.py  |
  +-------+  +---------+  +--------+  +----------+  +------------+
        |           |           |          |                    |
  +-----v-----------v-----------v----------v--------------------v--+
  |                  CORE MODULES (src/)                           |
  |  data_preprocessing.py    model_training.py                   |
  |  monitoring/drift.py      monitoring/stability.py             |
  +---------------------------+-----------------------------------+
                              |
  +---------------------------v-----------------------------------+
  |                    DATA / MODEL LAYER                         |
  |  data/german_credit_data.csv                                  |
  |  models/{lr,rf,xgb,lgbm}_model.pkl                           |
  |  models/shap_values/{lr,rf,xgb}_shap.npy                     |
  |  models/metrics.json                                          |
  |  models/model_cards/*.json                                    |
  +---------------------------------------------------------------+

---

## 3. Data Preprocessing

### 3.1 Validation layer (run before any preprocessing)

  Check 1: File exists and is readable
  Check 2: Expected columns present
  Check 3: No duplicate rows
  Check 4: Target column 'Risk' exists and is binary
  Check 5: Numeric columns within plausible range
            - Age: 18-100
            - Credit amount: > 0
            - Duration: > 0

### 3.2 Feature engineering

  New features to engineer from raw columns:

  debt_to_income_proxy     = credit_amount / (duration * 100)
                             Proxy for monthly payment burden

  log_credit_amount        = log1p(credit_amount)
                             Reduce right skew

  age_group                = cut(age, [0,25,35,50,100])
                             Bucketed age for fairness analysis

  credit_per_month         = credit_amount / duration
                             Average monthly repayment

  high_credit_flag         = (credit_amount > 5000).astype(int)
                             Binary flag for large loans

  saving_checking_combined = saving_accounts_ord + checking_account_ord
                             Combined liquidity signal

### 3.3 Encoding strategy

  Numeric columns (StandardScaler):
    age, credit_amount, duration, log_credit_amount,
    debt_to_income_proxy, credit_per_month

  Ordinal columns (OrdinalEncoder with explicit category order):
    saving_accounts  → [little=0, moderate=1, quite rich=2, rich=3]
    checking_account → [little=0, moderate=1, rich=2]
    job              → [0, 1, 2, 3] (already numeric)

  One-hot columns (drop_first=True):
    sex, housing, purpose

### 3.4 Class imbalance

  Check imbalance ratio. If > 2:1:
    - Apply class_weight='balanced' for sklearn models
    - Apply scale_pos_weight for XGBoost/LightGBM
    - Optionally apply SMOTE (from imblearn) for training set only

### 3.5 Artifacts saved

  models/preprocessor.pkl         ← full pipeline
  data/processed/X_train.parquet
  data/processed/X_test.parquet
  data/processed/y_train.parquet
  data/processed/y_test.parquet
  data/processed/df_raw_test.parquet   ← for fairness (has original Age, Sex)
  data/processed/feature_names.json

---

## 4. Model Training

### 4.1 Models

  Model 1: Logistic Regression (lr)
    Baseline. Fully interpretable via coefficients.
    Params: C=1.0, max_iter=1000, class_weight='balanced'
    HPO search: C in [0.001, 0.01, 0.1, 1, 10, 100]

  Model 2: Random Forest (rf)
    Semi-transparent ensemble. Native feature importance.
    Params: n_estimators=300, max_depth=12, class_weight='balanced'
    HPO: n_estimators, max_depth, min_samples_split via Optuna

  Model 3: XGBoost (xgb)
    High performance gradient boosting. Best SHAP TreeExplainer support.
    Params: n_estimators=500, lr=0.05, max_depth=6, subsample=0.8
    HPO: learning_rate, max_depth, n_estimators, subsample, colsample_bytree

  Model 4: LightGBM (lgbm)
    Fastest training, leaf-wise growth, high AUC.
    Params: n_estimators=500, learning_rate=0.05, num_leaves=31
    HPO: num_leaves, learning_rate, min_child_samples

### 4.2 Evaluation protocol

  - 5-fold stratified cross-validation
  - Report mean and std of each metric across folds
  - Hold-out test evaluation (final, one time only)

  Metrics per model:
    accuracy            overall correctness
    precision_macro     correctness of positive predictions
    recall_macro        coverage of actual positives
    f1_macro            harmonic mean of P and R
    roc_auc             discrimination ability
    average_precision   area under PR curve (better for imbalanced)
    brier_score         calibration quality (lower is better)
    log_loss            probabilistic calibration
    ks_statistic        Kolmogorov-Smirnov separation between classes

  Save all to models/metrics.json including CV folds.

### 4.3 Model cards

  For each model, generate models/model_cards/{key}_card.json:
  {
    "model_id": "xgb_v1",
    "model_type": "XGBoost",
    "training_date": "2024-03-15",
    "dataset": "German Credit Dataset (UCI)",
    "n_train": 800,
    "n_test": 200,
    "features": [...],
    "hyperparameters": {...},
    "cv_metrics": {...},
    "test_metrics": {...},
    "intended_use": "Credit risk assessment for retail banking",
    "limitations": "Trained on German data 1994. May not generalise.",
    "ethical_considerations": "Protected attributes: age, sex, job"
  }

---

## 5. Explainability Module Design

### 5.1 SHAP — Global Analysis (src/explainability/global_xai.py)

  TreeExplainer for RF, XGBoost, LightGBM
  LinearExplainer for Logistic Regression

  Outputs:
  a) SHAP Summary Plot (beeswarm)
     x-axis: SHAP value (positive = increases default risk)
     y-axis: feature ranked by mean |SHAP|
     color:  feature value (blue=low, red=high)
     Implement in Plotly (scatter with custom colorscale — not matplotlib)

  b) SHAP Bar Plot (mean absolute SHAP per feature)
     Horizontal bar, sorted descending
     Include standard deviation whiskers

  c) SHAP Dependence Plot
     x-axis: feature value
     y-axis: SHAP value for that feature
     color:  interaction feature (auto-selected by max interaction)
     Show regression trend line overlay

  d) SHAP Interaction Values
     Matrix: N_features x N_features heatmap
     Cell (i,j) = mean |SHAP interaction| between feature i and j
     Only compute for XGBoost (native support)

  e) Feature Ranking Comparison Table
     Columns: Feature | LR Rank | RF Rank | XGB Rank | LGBM Rank | Consensus Rank
     Consensus = Borda count across all models

### 5.2 SHAP — Local Analysis (src/explainability/local_xai.py)

  For a single instance:

  a) SHAP Waterfall Plot
     Waterfall showing contribution of each feature to final prediction
     Base value (E[f(x)]) -> ... feature contributions ... -> f(x)
     Red bars: features increasing risk
     Blue/green bars: features decreasing risk
     Implement in Plotly — NOT matplotlib shap plots

  b) SHAP Force Plot (as horizontal stacked bar)
     Single row: shows base value + positive pushes + negative pushes
     Implement with custom Plotly stacked bar

  c) Decision Plot
     Multi-step line showing cumulative SHAP contribution
     From base value, each feature bends the line toward final prediction

  d) Multi-Model SHAP Comparison
     Side by side waterfall charts for all 4 models on same instance
     Shows where models disagree on which features matter

### 5.3 LIME (src/explainability/local_xai.py)

  LimeTabularExplainer with:
    kernel_width=0.25 (tighter neighborhood for fidelity)
    num_features=12
    num_samples=5000

  Outputs per instance:
  a) LIME Feature Bar Chart (Plotly)
  b) LIME vs SHAP Agreement Score
     Spearman rank correlation between LIME and SHAP feature rankings
     Display as agreement percentage: "LIME and SHAP agree on top-5 features: 80%"
  c) LIME Local Fidelity Score
     R^2 of local linear model in the neighborhood

### 5.4 Surrogate Model (src/explainability/surrogate.py)

  Global surrogate: Decision Tree mimicking each black-box model

  Training:
    surrogate = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10)
    fit on pseudo-labels from black-box model

  Outputs:
  a) Surrogate fidelity score (agreement rate with original model)
  b) Surrogate accuracy score (agreement with true labels)
  c) Rule extraction: convert tree to human-readable if-then rules
     Format:
       Rule 1: IF checking_account <= 1 AND credit_amount > 5000
               THEN High Risk (confidence: 0.82, support: 12.3%)
       Rule 2: IF saving_accounts >= 2 AND duration <= 18
               THEN Low Risk (confidence: 0.91, support: 18.7%)
  d) Full tree depth/leaf/node statistics
  e) Tree visualization: graphviz-style via Plotly treemap or sunburst

### 5.5 Counterfactual Analysis (src/explainability/counterfactual.py)

  Using DiCE-ML (Diverse Counterfactual Explanations)

  For a rejected applicant, find minimal changes to flip to approved:

  Config:
    method='random'
    total_CFs=5               (5 counterfactual examples)
    desired_class='opposite'
    features_to_vary='all except sex'  (do not suggest protected attribute changes)
    proximity_weight=0.5
    diversity_weight=1.0

  Outputs per rejected instance:
  a) Counterfactual table:
     Original | CF1 | CF2 | CF3
     Show changed cells highlighted
  b) Action summary per CF:
     "Reduce loan amount from 8000 to 5500 (-31%)"
     "Increase saving account level from little to moderate"
     "Reduce duration from 36 to 24 months"
  c) Feasibility score:
     Which counterfactuals involve actionable features?
     Non-actionable: age, sex
     Actionable: credit_amount, duration, saving_accounts
  d) Minimum action set: the CF requiring fewest changes

### 5.6 Feature Interaction Analysis (src/explainability/interaction.py)

  SHAP Interaction Values (XGBoost only):
    shap.TreeExplainer(xgb_model).shap_interaction_values(X_test)

  Outputs:
  a) Interaction Heatmap
     N x N matrix heatmap using Plotly
     Color = mean absolute interaction SHAP value
     Symmetric matrix, diagonal = main SHAP effect
  b) Top 10 Feature Pair Interactions table
     Feature A | Feature B | Mean Interaction | Interpretation
  c) Interaction Dependence Plots
     For top 3 pairs: scatter plot of feature A value vs SHAP(A)
     colored by feature B value
     Shows how B modulates the effect of A

### 5.7 Partial Dependence & ICE (src/explainability/global_xai.py)

  PDP:
    sklearn.inspection.partial_dependence
    grid_resolution=100 points
    For top 6 features by importance

  ICE:
    Sample 100 individuals from test set
    Compute individual conditional expectations
    Overlay ICE lines (low opacity) + PDP mean line (bold)
    Color ICE lines by: actual label (red=bad, green=good)
    Detect heterogeneous effects: high ICE variance = non-linear feature

  PDP Interaction (2D):
    For top 2 feature pairs
    Heatmap: feature A x feature B -> predicted probability
    Plotly surface plot for 3D view

---

## 6. Fairness Module Design

### 6.1 Protected attributes

  age_group:       <30 (young) vs 30-50 (mid) vs >50 (senior) — 3 groups
  sex:             male vs female — 2 groups
  job_level:       unskilled (0,1) vs skilled (2,3) — 2 groups

### 6.2 Fairness metrics (5 total)

  Metric 1: Demographic Parity Difference
    Definition: max(approval_rate by group) - min(approval_rate by group)
    Threshold: < 0.10 = Fair
    Formula: DPD = |P(Y_hat=1|A=0) - P(Y_hat=1|A=1)|

  Metric 2: Equal Opportunity Difference
    Definition: difference in True Positive Rate across groups
    Threshold: < 0.10 = Fair
    Formula: EOD = |TPR(A=0) - TPR(A=1)|

  Metric 3: Equalized Odds
    Both TPR and FPR must be equal across groups
    Report both TPR gap and FPR gap
    Threshold: both < 0.10 = Fair

  Metric 4: Disparate Impact Ratio
    Definition: min(approval_rate) / max(approval_rate)
    Threshold: > 0.80 = Fair (80% rule, EEOC standard)
    Formula: DIR = min_g(P(Y_hat=1|A=g)) / max_g(P(Y_hat=1|A=g))

  Metric 5: Predictive Parity
    Positive predictive value equal across groups
    Formula: |PPV(A=0) - PPV(A=1)|
    Threshold: < 0.10 = Fair

### 6.3 Bias mitigation

  Pre-processing: Reweighing
    Assign sample weights to equalise group representation
    Reweight = (P(A=a) * P(Y=y)) / P(A=a, Y=y)
    Retrain models with sample_weight

  Post-processing: Threshold Optimization
    Use fairlearn ThresholdOptimizer
    Constraint: DemographicParity or EqualizedOdds
    Show accuracy/fairness tradeoff curve

  Report: before vs after mitigation table
    Metric | Original | After Reweighing | After Threshold Opt
    Show what was gained and what was lost

### 6.4 Fairness vs Accuracy tradeoff

  X-axis: Demographic Parity Difference (lower = fairer)
  Y-axis: ROC-AUC (higher = more accurate)
  Points: Original LR, RF, XGB, LGBM + mitigated versions
  Pareto frontier line
  Label optimal operating points

---

## 7. Monitoring Module Design

### 7.1 Population Stability Index (PSI)

  Compares feature distributions between train and test populations.
  PSI < 0.10: No significant shift
  PSI 0.10-0.25: Moderate shift, monitor
  PSI > 0.25: Significant shift, retraining required

  Formula:
    PSI = sum((Actual_i - Expected_i) * ln(Actual_i / Expected_i))

  Compute for all numeric features.
  Display as color-coded table: green/amber/red.

### 7.2 Kolmogorov-Smirnov Test

  For each numeric feature: KS test between train and test distributions.
  Report: KS statistic, p-value, pass/fail at 0.05 significance.

### 7.3 Gini Stability Index

  Gini = 2*AUC - 1 (monotonic transform of AUC)
  Track across cross-validation folds.
  Report mean, std, min, max.
  Flag if std > 0.05.

### 7.4 Calibration Analysis

  Plot predicted probability distributions for each class.
  Reliability diagram (calibration curve) for each model.
  Brier score decomposition: reliability + resolution + uncertainty.

---

## 8. UI Design System

### 8.1 Visual language

  Theme:           Dark. Charcoal-navy base with electric accent.
                   Inspired by Bloomberg Terminal + Palantir Gotham.
                   NO generic Streamlit appearance. Override everything.

  Color palette:
    --bg-primary:    #08090d    (near-black, slight blue cast)
    --bg-secondary:  #111318    (card background)
    --bg-tertiary:   #1a1d26    (elevated surface)
    --border:        #232736    (subtle borders)
    --border-accent: #2e4a7a    (active borders)
    --text-primary:  #e8eaf0    (main text)
    --text-secondary:#8a90a8    (muted text)
    --text-tertiary: #555d78    (disabled, labels)
    --accent:        #4d9de0    (electric blue — primary action)
    --accent-dim:    #1e3a5c    (accent background)
    --success:       #2ecc71    (approved, good)
    --success-dim:   #0d3a20
    --danger:        #e74c3c    (rejected, bad risk)
    --danger-dim:    #3a0d0d
    --warning:       #f39c12    (moderate risk, caution)
    --warning-dim:   #3a2a0d
    --neutral:       #6c757d

  Typography:
    Display font:  'DM Mono' — technical, precise, distinctive
    Body font:     'Syne' — geometric, modern, not overused
    Data font:     'JetBrains Mono' — for numbers, code, tables
    Sizes:
      --text-xs:   0.70rem
      --text-sm:   0.80rem
      --text-base: 0.90rem
      --text-lg:   1.05rem
      --text-xl:   1.25rem
      --text-2xl:  1.6rem
      --text-3xl:  2.2rem

  Spacing:
    Use 4px base grid. All spacing multiples of 4.
    Cards: padding 24px. Gap between cards: 16px.

  Borders:
    Cards: border-radius 8px. No rounded bubbles.
    Accented left border on info panels: 3px solid var(--accent)
    Active state borders: var(--border-accent)

  Animations:
    Transitions: all 0.18s ease
    Skeleton loading states on data cards
    Number counters animate from 0 on page load (CSS counter animation)
    NO bouncing, NO spinning, NO excessive motion

### 8.2 SVG Icon library

  Build an icons dict in components/layout.py with inline SVG strings.
  All SVGs: width=16 height=16, fill=currentColor, no external deps.

  Required icons:
    icon_chart_bar      → bar chart shape
    icon_target         → crosshair / bullseye
    icon_shield         → protection / fairness
    icon_tree           → decision tree
    icon_layers         → model stacking
    icon_warning        → triangle with exclamation
    icon_check          → checkmark circle
    icon_cross          → X circle
    icon_drift          → wave / drift signal
    icon_report         → document lines
    icon_magnify        → magnifying glass
    icon_branch         → git branch / counterfactual
    icon_compare        → split view / comparison
    icon_interaction    → network nodes

### 8.3 Page layouts

  Sidebar:
    Width: 260px (set via CSS override, not st.sidebar default width)
    Logo area: 60px height
    Navigation: custom CSS list items, active state with left border accent
    System status section at bottom: model status, last training time

  Main area:
    Max-width: 1400px, centered
    Page header: 56px height strip with breadcrumb + page description
    Content grid: 12-column CSS grid
    Standard card: bg-secondary, 8px border-radius, 1px border, 24px padding

  Data tables:
    Custom CSS: zebra striping with bg-secondary/bg-tertiary
    Header: bg-tertiary, uppercase, letter-spacing 0.08em, text-tertiary
    Numbers: right-aligned, JetBrains Mono
    Color-coded cells: red/green/amber based on value thresholds
    No default Streamlit dataframe styling

### 8.4 Plotly chart standard config

  Every Plotly chart must use:
    template='plotly_dark'
    paper_bgcolor='rgba(0,0,0,0)'
    plot_bgcolor='rgba(17,19,24,0.95)'
    font_family='JetBrains Mono'
    font_color='#8a90a8'
    title_font_color='#e8eaf0'
    title_font_size=14
    title_font_family='DM Mono'
    gridcolor='#232736'
    zerolinecolor='#2e4a7a'
    margin: l=60, r=20, t=50, b=50
    height: varies by chart type (300 for mini, 450 for standard, 600 for large)

---

## 9. Page Specifications

### Page 01 — Risk Prediction

  Layout: sidebar form | main content area

  Sidebar inputs:
    Age                (slider: 18-75, step=1)
    Sex                (selectbox: male / female)
    Job Level          (selectbox: unskilled / unskilled-resident / skilled / highly-skilled)
    Housing            (selectbox: own / free / rent)
    Credit Amount      (number_input: 500-20000, step=100)
    Duration (months)  (slider: 6-72)
    Saving Accounts    (selectbox: little / moderate / quite rich / rich)
    Checking Account   (selectbox: little / moderate / rich)
    Purpose            (selectbox: full list)
    Model              (radio: LR / RF / XGB / LGBM)

  Main content (top row):
    Column A (40%): Gauge chart — risk score 0-100%
    Column B (20%): APPROVED / HIGH RISK status card
                    Probability breakdown: P(Good) and P(Bad) bars
    Column C (40%): Applicant profile summary table

  Main content (second row):
    Full-width SHAP waterfall chart for this prediction
    Label: "Why this prediction? — SHAP contribution breakdown"
    Base value shown. Each feature bar labeled with actual value.

  Main content (third row):
    Left: LIME explanation bar chart
    Right: SHAP vs LIME agreement indicator
           "These two independent methods agree on X of top 5 risk factors"

  Main content (fourth row):
    Counterfactual summary card:
    "If the following changes were made, outcome would change to APPROVED:"
    Minimal action table (1 row: what to change, how much, feasibility)

### Page 02 — Global Explainability

  Tab 1: Feature Importance
    Model selector (all 4 models)
    Horizontal bar chart per model (top 15 features)
    Below: Feature Ranking Comparison Table (all models side by side)
    Consensus ranking with Borda count

  Tab 2: SHAP Summary
    Model selector
    Beeswarm scatter (Plotly): SHAP value vs feature value, colored by magnitude
    Mean SHAP bar chart alongside
    Interpretation guide: what positive/negative SHAP means

  Tab 3: Partial Dependence Plots
    Feature selector (dropdown: any feature)
    PDP line + ICE overlay (50 sampled instances, 2 color groups by label)
    Note area: "High variance in ICE lines indicates heterogeneous effect"
    2D PDP heatmap for top feature pair

  Tab 4: SHAP Dependence
    Feature selector
    Scatter: feature value vs SHAP value
    Interaction feature overlay (auto or manual selector)
    Trend line + confidence band

### Page 03 — Local Explainability

  Instance selector: slider over test set index
  Show raw applicant profile in top card

  Row 1 (side by side):
    SHAP Waterfall Chart (Plotly, full color, base value shown)
    Decision Plot (cumulative SHAP from base to final)

  Row 2 (side by side):
    LIME Bar Chart
    SHAP Force Plot (horizontal stacked bar)

  Row 3:
    Multi-model comparison:
    "How do different models explain this same applicant?"
    4 mini waterfall charts (one per model) in 2x2 grid
    Highlight features where models disagree (|SHAP_i - SHAP_j| > threshold)

  Row 4:
    Agreement matrix:
    Spearman rank correlation between model SHAP rankings for this instance
    4x4 heatmap

### Page 04 — Counterfactual Analysis

  Applicant selector
  Show current prediction + risk score

  Counterfactual panel:
    5 counterfactual examples generated by DiCE
    Table: feature | original | CF1 | CF2 | CF3 | CF4 | CF5
    Changed cells highlighted with border
    Action labels: "Reduce by 31%" "Increase to moderate"

  Feasibility filter:
    Toggle: "Show only actionable counterfactuals"
    (Exclude changes to age, sex — non-actionable protected attributes)

  Minimum change summary:
    Highlight CF with fewest changes
    Action card: "To flip this decision, the minimum required change is:"
    Show each required action as a structured change item

  What-If Simulator:
    Manual slider overrides for any feature
    Live recalculation of risk score as user adjusts
    Show SHAP waterfall update

### Page 05 — Surrogate Rules

  Model selector (surrogate of which black-box model)
  Max depth selector: 3 / 4 / 5

  Metrics panel:
    Surrogate Fidelity: agreement rate with original model (gauge)
    Surrogate Accuracy: agreement with true labels (gauge)
    Compression: how much simpler is the surrogate?
    - Original model: N nodes
    - Surrogate tree: M nodes, depth D

  Decision rules panel:
    Full list of extracted if-then rules
    Each rule: condition | predicted class | confidence | support
    Sort by: confidence / support / depth
    Highlight rules relevant to a selected instance

  Tree visualization:
    Plotly treemap or sunburst showing tree structure
    Color by: predicted class, confidence, or support
    Click on node to see the rule path and statistics

### Page 06 — Feature Interactions

  SHAP Interaction Heatmap:
    N x N color matrix (Plotly heatmap)
    Color = mean |SHAP interaction value|
    Diagonal = main effect. Off-diagonal = pairwise interaction.
    Annotations on top 5 cells

  Top Interaction Pairs table:
    Rank | Feature A | Feature B | Mean Interaction | Effect Direction
    First 10 pairs sorted by interaction magnitude

  Interaction Dependence Plots:
    Pair selector (dropdown)
    Scatter: Feature A value vs SHAP(A) colored by Feature B value
    "Feature B moderates the effect of Feature A on risk"

### Page 07 — Fairness Audit

  Protected attribute selector: Age Group / Sex / Job Level
  Model selector

  Metric cards (top row, 5 cards):
    Demographic Parity Diff → value + FAIR/BIASED badge
    Equal Opportunity Diff  → value + FAIR/BIASED badge
    Equalized Odds          → TPR gap + FPR gap
    Disparate Impact Ratio  → value + PASS/FAIL 80% rule
    Predictive Parity Diff  → value + FAIR/BIASED badge

  Visualization row:
    Left: Approval rate by group (grouped bar)
    Right: TPR and FPR by group (dual bar)

  Bias Mitigation panel:
    Button: "Apply Reweighing"
    Button: "Apply Threshold Optimization"
    Show before/after comparison table

  Fairness vs Accuracy scatter:
    All 4 models plotted
    Pareto frontier
    User can click model point to see details

  Cross-model fairness matrix:
    Rows: models | Columns: protected attributes | Cells: DPD value with color

### Page 08 — Model Comparison

  Metrics summary table:
    Rows: LR, RF, XGB, LGBM
    Columns: Accuracy, Precision, Recall, F1, AUC, Brier, KS, Gini
    CV mean +/- std shown
    Best per column highlighted in accent color

  ROC Curves:
    All 4 models overlaid on one Plotly chart
    Each with its own color. AUC in legend.
    Random classifier diagonal reference line

  Precision-Recall Curves:
    All 4 models overlaid
    More informative for imbalanced data

  Confusion Matrices:
    4 side-by-side Plotly heatmaps
    Normalized (show percentages, not counts)
    Color: red spectrum for errors, blue/green for correct

  Calibration Curves:
    Reliability diagram for each model
    Perfectly calibrated diagonal reference
    Shows whether model probabilities are trustworthy

  Surrogate Fidelity Summary:
    Table: model | surrogate_fidelity | surrogate_accuracy | tree_depth | n_rules

  XAI Capability Matrix:
    Model | Global FI | SHAP | LIME | PDP | Surrogate | Counterfactual | Interaction
    Checkmark/cross for each capability

### Page 09 — Drift Monitor

  Dataset overview stats:
    Train distribution vs Test distribution side by side

  PSI Table:
    Feature | PSI Value | Status (OK / Warning / Critical)
    Color coded rows

  KS Test Table:
    Feature | KS Statistic | p-value | Pass/Fail

  Feature distribution comparison:
    Dropdown to select feature
    Overlaid histogram: train vs test

  Gini stability:
    Per fold Gini values with box plot
    Alert if CV std > 0.05

  Calibration drift:
    Predicted probability distribution for each model

### Page 10 — Regulatory Report

  Model card viewer:
    Dropdown: select model
    Render full model card as structured table
    Fields: ID, type, date, dataset, features, hyperparams, metrics, limitations

  Export panel:
    Button: "Generate PDF Audit Report"
    Report includes:
      - Executive summary with all model metrics
      - Fairness audit results across all attributes and models
      - Top 10 global SHAP features per model
      - Surrogate decision rules
      - Model cards
      - Drift assessment
      - Regulatory checklist: GDPR Art 22, SR 11-7, EU AI Act

  Regulatory checklist:
    Checkbox table of compliance items
    User can mark which are addressed

---

## 10. Regulatory Reference

  GDPR Article 22: Right to explanation for automated decisions
    Requirement: Meaningful explanation of individual predictions
    Our response: SHAP waterfall, LIME, counterfactuals per prediction

  SR 11-7 Model Risk Management (Federal Reserve):
    Requirement: Model documentation, validation, ongoing monitoring
    Our response: Model cards, CV metrics, drift monitoring module

  EU AI Act (High Risk — Credit Scoring):
    Requirement: Human oversight, explainability, bias testing
    Our response: Fairness audit, mitigation options, regulatory report

---

## 11. Expected Performance Benchmarks

  Model               Accuracy   AUC     F1 Macro   Train Time
  Logistic Reg.       74-76%     0.78    0.72        <1s
  Random Forest       76-79%     0.82    0.75        5-10s
  XGBoost             78-81%     0.85    0.77        15-30s
  LightGBM            79-82%     0.86    0.78        5-10s
