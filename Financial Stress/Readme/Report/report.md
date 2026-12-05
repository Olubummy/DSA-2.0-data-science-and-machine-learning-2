
# MOBILE MONEY-BASED EARLY DETECTION OF FINANCIAL HARDSHIP

**DATA SCIENCE & MACHINE LEARNING PROJECT**

# MOBILE MONEY-BASED EARLY DETECTION OF FINANCIAL HARDSHIP

*A machine learning approach to predicting customer liquidity stress*

**Research Question:** Can mobile money transactions be used to identify early signs of financial hardship?

---

**Prepared by:** [Insert student name(s)]

**Student ID(s):** [Insert student ID(s)]

**Course / Programme:** [Insert course or programme]

**Lecturer / Supervisor:** [Insert lecturer's name]

**Institution:** [Insert institution]

**Group Members:** [Insert actual group members and contributions]

**Submission Date:** [Insert date]

**FINAL PROJECT REPORT**

---

# FRONT MATTER

## Submission Information and Project Declaration

This document presents the end-to-end analysis undertaken for the mobile money financial hardship prediction project. It records the project objective, data exploration, preparation decisions, modelling experiments, validation results, business interpretation and final test prediction workflow.

### Project Information

| Item | Details |
|---|---|
| Project title | Mobile Money-Based Early Detection of Financial Hardship |
| Problem type | Supervised binary classification |
| Target variable | `liquidity_stress_next_30d` |
| Training / validation | 40,000 original records; 32,000 training and 8,000 validation |
| Test dataset | 30,000 customer records |
| Selected model | Original HistGradientBoostingClassifier |
| Primary evaluation | Log Loss (60%) and ROC-AUC (40%) |
| Final prediction file | `mobile_money_test_predictions.csv` |

### Group Members and Contributions

Complete this table with the actual names and contributions of everyone who collaborated on the project.

| Member name | Student ID | Main contribution |
|---|---|---|
| [Insert member 1] | [Insert ID] | [Describe actual contribution] |
| [Insert member 2] | [Insert ID] | [Describe actual contribution] |
| [Insert member 3] | [Insert ID] | [Describe actual contribution] |
| [Insert member 4, if applicable] | [Insert ID] | [Describe actual contribution] |

### Declaration

We declare that this report represents the work completed for the project and that external sources used to explain methods and algorithms are acknowledged in the references. Any use of AI assistance, shared code or external resources should be disclosed in accordance with the institution's academic integrity policy.

**Student / Team Signature:** __________________________

**Date:** __________________________

---

## Abstract

This project investigates whether historical mobile money transaction behaviour can be used to identify early signs of financial hardship by predicting whether a customer will experience liquidity stress within the next 30 days. The project uses a customer-level dataset containing six months of aggregated mobile money history, customer profile variables and monthly average account balances.

The original training data contained 40,000 records and 184 columns: 182 predictors, one customer identifier and one binary target. Initial inspection identified no missing values, duplicate records, duplicate identifiers, negative numerical values or constant original predictor columns. Exploratory analysis found that 15% of customers belonged to the liquidity-stress class, indicating a class-imbalanced dataset.

Feature engineering produced 202 additional variables across transaction aggregation, transaction trends, cash-flow proxies and account balance behaviour. After removing 23 redundant or training-constant features, 361 predictors remained. One-Hot Encoding produced 12 categorical indicators, resulting in 368 model inputs. StandardScaler, MinMaxScaler and RobustScaler were evaluated for Logistic Regression; tree-based models were trained on unscaled numerical inputs.

Logistic Regression, Random Forest and HistGradientBoosting models were developed and compared. The original HistGradientBoosting model was selected based on the strongest validation results: Log Loss 0.244315, ROC-AUC 0.912675, Brier Score 0.073911 and Average Precision 0.707818. The best tested classification threshold was 0.30 by F1-score (0.6433), although threshold choice depends on intervention priorities.

Feature analyses highlighted recent changes in account balances and incoming transaction values as important behavioural signals. Customers with the largest declines in these measures had notably higher observed stress rates in the validation dataset. These are predictive associations, not causal effects.

The selected model was applied to a separate 30,000-record test dataset and generated 30,000 probability predictions. The final CSV file passed structural, identifier and probability validation checks. Test labels were not available, so an external test score remains unconfirmed.

### Keywords

Mobile money; financial hardship; liquidity stress; binary classification; feature engineering; Random Forest; gradient boosting; probability calibration; early-warning system.

---

## Executive Summary

The purpose of this project was to determine whether mobile money transaction patterns could provide useful early-warning signals of financial hardship. The prediction target was whether a customer would experience liquidity stress within the next 30 days. The work followed a structured process from problem definition and data understanding to test prediction generation.

| Project element | Summary |
|---|---|
| Data | 40,000 training records; six months of monthly aggregated transaction features; 30,000 separate test records |
| Class balance | 34,000 non-stress records (85%); 6,000 stress records (15%) |
| Feature engineering | 202 new features across aggregation, trends, cash-flow proxies and balances; 361 selected predictors after removal |
| Model inputs | 356 numerical features plus 12 One-Hot encoded categorical indicators = 368 inputs |
| Scaling experiments | StandardScaler, MinMaxScaler and RobustScaler compared for Logistic Regression |
| Models tested | Logistic Regression, original/tuned Random Forest, original/tuned HistGradientBoosting |
| Selected model | Original HistGradientBoostingClassifier |
| Validation performance | Log Loss 0.244315; ROC-AUC 0.912675; Brier 0.073911; Average Precision 0.707818 |
| Threshold finding | 0.30 achieved the highest tested F1-score: 0.6433 |
| Test prediction | 30,000 probabilities generated; submission CSV validated |

**The two strongest behavioural indicators** investigated were the percentage change in recent account balances and the percentage change in selected incoming transaction values. Customers with the largest declines in these measures had notably higher observed stress rates in the validation dataset. These are predictive associations, not causal effects.

**Model-selection decision:** The original HistGradientBoosting model was retained because it achieved the best validation Log Loss, ROC-AUC, Brier Score and Average Precision among the evaluated candidates.

---

## Table of Contents

- [Front Matter](#front-matter)
- [Phase 1: Problem Understanding](#phase-1-problem-understanding)
  - [1. Problem Definition](#1-problem-definition)
  - [2. Data Understanding](#2-data-understanding)
  - [3. Dataset Inspection and Data Quality](#3-dataset-inspection-and-data-quality)
- [Phase 2: Data Exploration and Preparation](#phase-2-data-exploration-and-preparation)
  - [4. Exploratory Data Analysis](#4-exploratory-data-analysis-target-distribution)
  - [5. Data Cleaning and Preparation](#5-data-cleaning-and-preparation)
  - [Feature Engineering](#54-feature-engineering-overview)
  - [Categorical Encoding](#58-categorical-encoding-and-final-model-matrix)
  - [Standardization, Normalization and Robust Scaling](#59-standardization-using-standardscaler)
- [Phase 3: Model Development and Training](#phase-3-model-development-and-training)
  - [6. Logistic Regression Baseline](#6-logistic-regression-baseline-model)
  - [7. Random Forest Development and Tuning](#7-random-forest-baseline-and-class-weight-experiments)
  - [8. HistGradientBoosting Development and Tuning](#8-histgradientboosting-development-and-tuning)
- [Phase 4: Model Evaluation, Interpretation and Selection](#phase-4-model-evaluation-interpretation-and-selection)
  - [9. Final Model Comparison and Selection](#9-final-model-comparison-and-selection)
  - [10. Feature Importance](#10-feature-importance-analysis)
  - [11. Permutation Importance](#11-permutation-importance-analysis)
  - [12. Business Interpretation](#12-business-interpretation-of-leading-predictors)
  - [13. Probability Calibration and Brier Score](#13-probability-calibration-and-brier-score)
  - [14. Classification Threshold Evaluation](#14-classification-threshold-evaluation-histgradientboosting)
- [Phase 5: Final Prediction and Reporting](#phase-5-final-prediction-and-reporting)
  - [15. Test Dataset Preparation and Validation](#15-test-dataset-preparation-and-validation)
  - [16. Final Predictions, Conclusion and Recommendations](#16-final-predictions-conclusion-and-recommendations)
- [References](#references)

> The Word/PDF edition has fixed page numbers. Page numbers are omitted here because GitHub Markdown reflows content according to screen size.

## List of Figures

| Figure | Title |
|---:|---|
| 1 | End-to-end project workflow |
| 2 | Training target distribution |
| 3 | Customer profile counts by gender and region |
| 4 | Observed stress rates across customer categories |
| 5 | Relative differences in selected class medians |
| 6 | Stress rate by M1 bank-transfer volume |
| 7 | Selected Spearman correlations with target |
| 8 | Engineered feature blocks |
| 9 | Feature matrix progression |
| 10 | Illustrative scaling transformations |
| 11 | Logistic Regression Log Loss by scaler |
| 12 | Logistic Regression ROC-AUC by scaler |
| 13 | Validation comparison of leading models |
| 14 | Top ten Random Forest feature importances |
| 15 | Top ten permutation importance results |
| 16 | Stress rate by account-balance trend group |
| 17 | Stress rate by incoming-transaction trend group |
| 18 | HistGradientBoosting calibration curve |
| 19 | Brier Score comparison |
| 20 | Threshold metric trade-offs |
| 21 | Customers flagged by threshold |
| 22 | F1-score comparison across thresholds |
| 23 | Confusion matrix at threshold 0.30 |
| 24 | Summary range of test probabilities |
| 25 | Test prediction pipeline |

## List of Tables

| Table | Title |
|---:|---|
| 1 | Project information |
| 2 | Training dataset feature groups |
| 3 | Initial data quality checks |
| 4 | Target class distribution |
| 5 | Categorical profile and stress rates |
| 6 | Chi-square results |
| 7 | Numerical feature summaries |
| 8 | Class-specific medians |
| 9 | Bank-transfer groups |
| 10 | Selected Spearman correlations |
| 11 | Feature engineering blocks |
| 12 | Redundant feature removals |
| 13 | Encoding and scaling results |
| 14 | Logistic Regression results |
| 15 | Random Forest class-weight experiment |
| 16 | Random Forest hyperparameter search |
| 17 | HistGradientBoosting tuning |
| 18 | Model comparison |
| 19 | Feature importance and permutation importance |
| 20 | Balance and inflow quintile results |
| 21 | Calibration results and Brier comparison |
| 22 | HistGradientBoosting threshold results |
| 23 | Random Forest threshold results |
| 24 | Test-data quality and final validation |

### Abbreviations

AP = Average Precision; ARPU = Average Revenue Per User; AUC = Area Under the Curve; CV = Cross-Validation; EDA = Exploratory Data Analysis; FN/FP = False Negative/False Positive; IQR = Interquartile Range; ML = Machine Learning; ROC = Receiver Operating Characteristic; TN/TP = True Negative/True Positive.

---

# PHASE 1: PROBLEM UNDERSTANDING

## 1. Problem Definition

### 1.1 Background and context

Mobile money is used for receiving income and transfers, making payments, depositing cash, sending funds and withdrawing money. It provides a useful record of customer financial activity. However, a customer may continue transacting while experiencing pressure on available funds, lower incoming payments or declining account balances.

Financial hardship may become visible only after a customer misses an obligation or experiences a more severe disruption. Historical transaction behaviour may provide earlier signals. This project tests whether aggregated mobile money data can be used to identify customers likely to experience liquidity stress in the following 30 days.

### 1.2 Problem statement

Financial institutions may have difficulty recognising emerging liquidity pressure early enough to offer appropriate assistance. The challenge is to interpret diverse transaction patterns across customers and distinguish meaningful signs of financial vulnerability from ordinary variation in activity. A data-driven model could support early identification, but its predictions must be evaluated carefully because false alerts and missed cases have different consequences.

### 1.3 Research question

**Can mobile money transaction patterns and customer information be used to identify early signs of financial hardship and predict whether a customer will experience liquidity stress within the next 30 days?**

### 1.4 Proposed solution

The proposed solution is a supervised binary classification model trained on six months of customer-level mobile money summaries. It estimates a probability for the positive class, `liquidity_stress_next_30d = 1`. The probability can be used to prioritise customer review or supportive outreach; it should not be treated as a diagnosis or a reason for automatic adverse action.

### 1.5 Business value

- Identify transaction patterns associated with future liquidity stress.
- Prioritise customers for voluntary and proportionate financial support.
- Provide evidence about changes in balances, inflows and withdrawals.
- Support an early-warning process while retaining human review and customer safeguards.

### 1.6 Objectives, Scope and Success Criteria

#### Project objectives

- Understand the structure and quality of six-month mobile money history.
- Explore relationships between customer attributes, transaction patterns and liquidity stress.
- Engineer features describing totals, activity, trends, cash-flow proxies and account balances.
- Compare classification models using probability-focused evaluation.
- Select a model based on validation performance and generate predictions for the separate test set.

#### Scope and assumptions

The analysis uses a customer-level snapshot dataset with monthly transaction aggregates rather than raw event-by-event transaction timestamps. M1 is treated as the most recent month and M6 as the oldest. Recent trends are compared using M1–M3 against M4–M6. Cash-flow features are category-based proxies, not complete accounting statements of income and expenditure.

#### Primary evaluation criteria

| Metric | Project weighting | Interpretation | Preferred direction |
|---|---:|---|---|
| Log Loss | 60% | Quality of predicted probabilities | Lower |
| ROC-AUC | 40% | Ranking/discrimination between classes | Higher |

#### Additional metrics

Brier Score measures mean squared error of probabilistic predictions. Average Precision summarises precision across recall increments and is useful in imbalanced classification. Precision measures the proportion of flagged customers who are positive; recall measures the proportion of positive customers detected; specificity measures the proportion of negatives correctly rejected; F1-score is the harmonic mean of precision and recall. Accuracy is reported with caution because the target is imbalanced (Fawcett, 2006; Saito & Rehmsmeier, 2015; Brier, 1950).

### End-to-end workflow

![Figure 1: End-to-end project workflow](assets/figures/fig01_workflow.png)

*Figure 1. End-to-end project workflow, from business framing to final reporting.*

---

## 2. Data Understanding

### 2.1 Dataset overview

The training file contained 40,000 customer snapshots and 184 columns. The 182 predictor columns comprise customer profile fields, a 90-day activity rate, monthly transaction summaries and six average balance features. The remaining columns are the customer snapshot identifier and target variable.

| Dataset item | Value | Description |
|---|---:|---|
| Training records | 40,000 | Customer-level snapshots |
| Original columns | 184 | 182 predictors + ID + target |
| Predictor columns | 182 | Inputs before feature engineering |
| Identifier | ID | Used for matching, not modelling |
| Target | `liquidity_stress_next_30d` | Binary future outcome |
| Observation window | 6 months | M1 recent; M6 oldest |

### 2.2 Unit of analysis and time structure

The unit of analysis is a customer snapshot. Transaction variables are monthly aggregates. They are not individual transaction events with timestamps. This distinction matters because the model learns from summary behaviour over six months, not from a chronological sequence of each payment or transfer.

### 2.3 Target definition

| Target value | Interpretation |
|---:|---|
| 0 | Customer does not experience liquidity stress in the next 30 days. |
| 1 | Customer experiences liquidity stress in the next 30 days. |

The target is known in the training dataset and withheld in the separate test dataset. The task is therefore supervised learning during development and probability prediction for unlabeled test records.

### 2.4 Data provenance note

*The project data and accompanying data dictionary were supplied as project materials. A full publisher, collection date, sampling frame and jurisdiction were not included in the materials reviewed for this report. These provenance details should be added if the course dataset documentation provides them.*

### 2.5 Original Feature Inventory

The 182 original predictors are grouped below. Each transaction category has four monthly measurements repeated across six months, resulting in 24 fields per category and 168 transaction-behaviour fields overall.

| Feature group | Count | Examples / contents |
|---|---:|---|
| Customer profile | 7 | ARPU, age, gender, region, smartphone, segment, earning_pattern |
| Transaction activity | 1 | x_90_d_activity_rate |
| Transaction behaviour | 168 | 7 categories × 6 months × 4 measurements |
| Account balance | 6 | m1_daily_avg_bal through m6_daily_avg_bal |
| **Total predictors** | **182** | Before engineered features |

#### Transaction category map

| Category | Counterparty field | Measurements per month |
|---|---|---|
| Paybill | Companies | Volume, total value, highest amount, companies |
| Merchant pay | Merchants | Volume, total value, highest amount, merchants |
| Transfer from bank | Banks | Volume, total value, highest amount, banks |
| Mobile money send | Recipients | Volume, total value, highest amount, recipients |
| Received | Senders | Volume, total value, highest amount, senders |
| Deposit | Agents | Volume, total value, highest amount, agents |
| Withdraw | Agents | Volume, total value, highest amount, agents |

*The transaction fields provide different views of customer activity: frequency (volume), amount moved (total value), largest observed transaction (highest amount) and breadth of counterparties. Monthly average balances provide a separate view of funds held in the account.*

---

## 3. Dataset Inspection and Data Quality

The original training dataset was checked for dimensions, types, missing values, duplicated observations, identifier duplication, negative numeric values, target validity and constant columns. Potential outliers were also inspected using the Interquartile Range (IQR) approach.

| Inspection | Observed result | Decision |
|---|---|---|
| Shape | 40,000 × 184 | Consistent with expected structure |
| Missing values | 0 | No general imputation required |
| Duplicate records | 0 | No duplicate removal required |
| Duplicate IDs | 0 | Identifier uniqueness confirmed |
| Negative numeric values | 0 | No negative numeric values identified |
| Target values | 0 and 1 only | Valid binary target |
| Constant original predictors | 0 | No original constant predictors |
| Potential IQR outliers | Present in selected financial fields | Retained unless clearly erroneous |

### Outlier treatment rationale

Some financial variables had highly dispersed values. For example, ARPU ranged from 100.92 to 299,815.19, while the mean (24,480.98) exceeded the median (7,070.80). The difference is consistent with a right-skewed distribution. Large observations were not automatically deleted because unusual customer activity may be legitimate and potentially informative.

### Inspection conclusion

The original training data passed the main completeness and consistency checks. No blanket imputation, duplicate removal or outlier deletion was applied.

---

# PHASE 2: DATA EXPLORATION AND PREPARATION

## 4. Exploratory Data Analysis: Target Distribution

EDA was used to understand the outcome distribution before model training. The class balance matters because a classifier can appear accurate by predicting the majority class while failing to detect the less common but business-critical stress class. Precision-recall measures are therefore useful complements to ROC-AUC in imbalanced problems (Saito & Rehmsmeier, 2015).

![Figure 2: Target distribution](assets/figures/fig02_target_distribution.png)

*Figure 2. Distribution of the binary target in the 40,000-record training dataset.*

| Target class | Customers | Percentage |
|---|---:|---:|
| 0 – No stress | 34,000 | 85% |
| 1 – Stress | 6,000 | 15% |
| **Total** | **40,000** | **100%** |

### Interpretation

The training dataset contains approximately 5.67 non-stress customers for every stress customer. This imbalance was considered when evaluating model performance. Accuracy was not treated as a sufficient measure on its own. Log Loss and ROC-AUC were used as primary criteria, with Average Precision, precision, recall, F1-score and Brier Score used as supporting measures.

The 15% prevalence also provides a useful reference for Average Precision and the constant-probability Brier baseline. It does not justify assuming that any future test set has precisely the same class prevalence.

### 4.2 Exploratory Analysis: Gender and Region

![Figure 3: Customer profile counts](assets/figures/fig03_customer_profile_counts.png)

*Figure 3. Customer counts by gender and region. The supplied region labels are shortened in the chart for readability.*

| Gender | Customers | Share | Observed stress rate |
|---|---:|---:|---:|
| Female | 23,908 | 59.77% | 14.79% |
| Male | 16,092 | 40.23% | 15.32% |

#### Regional profile

| Region | Customers | Share | Stress rate |
|---|---:|---:|---:|
| Coastal & Eastern Corridor | 8,776 | 21.94% | 14.85% |
| Southern Highlands | 7,280 | 18.20% | 15.49% |
| Northern Highlands | 6,412 | 16.03% | 15.33% |
| Lake Zone (Northwest) | 5,368 | 13.42% | 14.79% |
| Central Zone | 5,044 | 12.61% | 14.79% |
| Western Zone | 4,536 | 11.34% | 15.41% |
| Islander | 2,584 | 6.46% | 13.43% |

Observed stress rates differed only modestly across gender and region. The chi-square tests returned p = 0.1477 for gender and p = 0.2333 for region; neither indicated a statistically significant association at the conventional 5% level. These tests describe associations in this dataset and do not establish that demographic groups are interchangeable or that subgroup performance is fair.

### 4.3 Exploratory Analysis: Segment and Earning Pattern

![Figure 4: Categorical stress rates](assets/figures/fig04_categorical_stress_rates.png)

*Figure 4. Observed liquidity-stress rates across selected gender, segment, earning-pattern and regional categories.*

| Feature / category | Customers | Share | Stress rate |
|---|---:|---:|---:|
| MVC | 20,532 | 51.33% | 12.56% |
| LVC | 15,732 | 39.33% | 17.23% |
| HVC | 3,736 | 9.34% | 19.03% |
| Weekly earner | 24,116 | 60.29% | 15.18% |
| Monthly earner | 9,844 | 24.61% | 14.51% |
| Irregular earner | 6,040 | 15.10% | 15.10% |

Customer segment showed a statistically significant association with the target (chi-square p ≈ 3.80 × 10⁻⁴⁵). HVC customers had the highest observed stress rate (19.03%), followed by LVC (17.23%) and MVC (12.56%). Earning pattern did not show a statistically significant association (p ≈ 0.2838).

The p-values for smartphone ownership (0.9753), gender (0.1477), region (0.2333) and earning pattern (0.2838) were not statistically significant at 5%. The result for segment should be interpreted as an association, not a causal effect or a reason for differential treatment without further fairness assessment.

### 4.4 Numerical Feature Exploration

| Feature | Observed summary | Analytical note |
|---|---|---|
| ARPU | Min 100.92; max 299,815.19 | Large spread; mean 24,480.98 exceeds median 7,070.80 |
| Age | 18 to 70 | Observed age range in the dataset |
| x_90_d_activity_rate | 0 to 1 | Bounded activity measure |
| M1 Paybill volume | 0 to 41 | Transaction frequency varies across customers |
| M1 Paybill total value | Maximum 2,987,089.24 | High-value observations retained pending validity evidence |

#### Numerical comparison by target class

| Feature | Median: class 0 | Median: class 1 |
|---|---:|---:|
| ARPU | 7,501.96 | 4,901.20 |
| Age | 45 | 44 |
| 90-day activity rate | 0.514 | 0.474 |
| M1 received volume | 4 | 1 |
| M1 withdrawal volume | 3 | 4 |
| M1 average balance | 5,412.72 | 3,366.28 |
| M6 average balance | 5,112.72 | 4,553.08 |

The stress class had lower median ARPU, activity, received volume and average balances, alongside higher M1 withdrawal volume. These class-level differences were used to guide feature engineering. They remain descriptive comparisons and should not be interpreted as causal relationships.

### 4.5 Class-Specific Median Comparisons

![Figure 5: Class median differences](assets/figures/fig05_class_median_differences.png)

*Figure 5. Percentage difference in selected feature medians: (stress-class median minus non-stress-class median) divided by the non-stress-class median.*

The relative-difference chart makes variables with different units easier to compare. The stress class had a 34.7% lower median ARPU, a 7.8% lower activity rate, a 75% lower M1 received transaction volume, and a 37.7% lower M1 average balance than the non-stress class. M1 withdrawal volume was approximately 33.3% higher. These differences suggest that both the availability of incoming funds and withdrawal behaviour deserve further examination.

#### Interpretation caution

The median differences do not prove that a change in any one variable causes liquidity stress. The model uses a combination of features and can capture interactions that are not represented by one-variable comparisons. The percentages are calculated directly from the class medians reported in the exploratory analysis.

### 4.6 Bank Transfer Activity Analysis

| M1 bank-transfer volume | Customers | Observed stress rate |
|---|---:|---:|
| Zero | 29,026 | 15.97% |
| One | 2,612 | 12.83% |
| Two to five | 5,209 | 10.75% |
| Above five | 3,153 | 14.87% |

![Figure 6: Bank transfer stress](assets/figures/fig06_bank_transfer_stress.png)

*Figure 6. Observed liquidity-stress rates by M1 transfer-from-bank volume group.*

Approximately 72.57% of records had zero bank-transfer transactions in M1. The chi-square statistic was approximately 105, with p ≈ 1.31 × 10⁻²², indicating an association between bank-transfer activity and the target. The pattern is non-monotonic: the two-to-five group had the lowest observed stress rate, while the above-five group had a higher rate. Transaction frequency should therefore be interpreted together with other behaviour.

### 4.7 Correlation Analysis

![Figure 7: Spearman correlations](assets/figures/fig07_spearman_correlations.png)

*Figure 7. Selected strongest Spearman correlations between numerical features and the target.*

| Feature | Spearman correlation |
|---|---:|
| balance_recent_vs_older_pct_change | -0.281350 |
| inflow_recent_vs_older_pct_change | -0.274369 |
| balance_recent_vs_older_change | -0.244385 |
| deposit_value_recent_vs_older_pct_change | -0.197956 |
| inflow_recent_vs_older_change | -0.187558 |
| net_flow_recent_vs_older_change | -0.185334 |
| net_flow_recent3m_avg | -0.181132 |
| withdraw_volume_older3m_zero | +0.169819 |

The negative coefficients indicate that lower recent activity relative to older activity tended to be associated with the positive stress class. The correlation magnitudes are not proof of causation and do not alone establish predictive usefulness. They informed the creation and later evaluation of recent-versus-older trend features.

---

## 5. Data Cleaning and Preparation

### 5.1 Target and identifier separation

The target `liquidity_stress_next_30d` and customer identifier `ID` were separated from the predictors. The ID was retained for prediction matching and excluded from model training.

### 5.2 Training and validation design

| Partition | Records | Share | Purpose |
|---|---:|---:|---|
| Training | 32,000 | 80% | Fit model parameters and preprocessing |
| Validation | 8,000 | 20% | Compare models, tune decisions and evaluate generalisation |
| **Total** | **40,000** | **100%** | Original training sample |

Stratified sampling was used for the applicable validation and cross-validation operations to maintain target-class proportions. Random state 42 was used in the reported splits and search configurations.

### 5.3 Data preparation sequence

![Figure 9: Feature matrix progression](assets/figures/fig09_feature_matrix_progression.png)

*Figure 9. Feature matrix progression from original predictors through engineered, selected and encoded inputs.*

The original data was inspected before new features were constructed. Missing-value, duplicate and negative-value checks did not require corrective transformations. Outlier candidates were retained. Feature transformations were created consistently for training, validation and test data.

### 5.4 Feature Engineering Overview

Feature engineering was used to convert monthly summaries into measures of customer activity, direction of change and account balance behaviour. The aim was to provide a model with both overall history and recent movement, rather than relying only on isolated monthly fields.

![Figure 8: Feature blocks](assets/figures/fig08_feature_blocks.png)

*Figure 8. Counts of engineered features in the four retained feature blocks (202 features total).*

| Feature block | Generated features | Purpose |
|---|---:|---|
| Transaction aggregation | 56 | Six-month volume, value, activity, highest amount, average transaction value and counterparties |
| Transaction trends | 112 | Recent M1–M3 versus older M4–M6 activity and changes |
| Cash-flow proxies | 18 | Incoming/outgoing category proxies and net-flow behaviour |
| Account balances | 16 retained | Level, variability and direction of balance movement |
| **Total engineered** | **202** | Added to 182 original predictors before selection |

The feature blocks were generated separately and then concatenated with the original predictors. The same calculations were later reproduced on the test data, and each test feature block was checked against its training counterpart.

### 5.5 Transaction Aggregation and Trend Features

#### Transaction aggregation: 56 features

Eight aggregate measures were generated for each of seven transaction categories: six-month total volume, six-month total value, average monthly volume, average monthly value, number of active months, maximum of monthly highest transaction amounts, average value per transaction and average monthly counterparties.

#### Transaction trends: 112 features

For each category, the recent period M1–M3 was compared with the older period M4–M6. The trend features included recent and older volume averages, volume changes, zero indicators and percentage changes; corresponding value measures; counterparty averages and changes; and recent/older active-month counts.

#### Trend formulas

**Absolute change:**

Recent-period average minus older-period average.

**Percentage change:**

(Recent-period average − older-period average) ÷ older-period average, with zero denominators handled by replacing infinite or undefined results and filling them with zero.

Example feature names include `paybill_volume_6m_total`, `received_value_6m_total`, `withdraw_value_older3m_avg` and `received_volume_recent_vs_older_change`. These measures capture both cumulative behaviour and changes over time.

### 5.6 Cash-Flow Proxies and Account Balance Features

#### Cash-flow proxy features: 18

Incoming proxies were formed from transfer-from-bank, received and deposit categories. Outgoing proxies were formed from paybill, merchantpay, mm_send and withdraw categories. Engineered fields included six-month inflow and outflow value proxies, a net-flow proxy, outflow-to-inflow ratio, recent/older averages, zero-period indicators and changes.

| Feature example | Interpretation |
|---|---|
| inflow_value_proxy_6m | Selected incoming transaction value total |
| outflow_value_proxy_6m | Selected outgoing transaction value total |
| net_flow_proxy_6m | Inflow proxy less outflow proxy |
| outflow_to_inflow_ratio_6m | Relationship between outgoing and incoming proxies |
| inflow_recent_vs_older_pct_change | Recent-versus-older inflow percentage change |

#### Account balance features: 16 retained

The balance block captured six-month mean, standard deviation, minimum, maximum, range, recent and older three-month averages, recent-versus-older absolute and percentage changes, latest-versus-oldest changes, recent and older variability, declining months and coefficient of variation.

Two constant balance features (`balance_older3m_zero` and `balance_zero_months_6m`) were removed when forming the 16-column balance block. The cash-flow measures are category-based proxies and should not be interpreted as complete income or expenditure records.

### 5.7 Redundancy Removal and Correlation Review

| Removal group | Count | Reason / examples |
|---|---:|---|
| Monthly-average engineered fields | 14 | Six-month total divided by six; volume and value averages for seven categories |
| Value older-period zero flags | 7 | Duplicate information relative to corresponding volume zero flags |
| Balance increasing-month count | 1 | Exact complement of declining-month count across five transitions |
| Training-constant no_inflow_6m | 1 | Zero for all 32,000 training rows; no variation available to learn |
| **Total removed after combination** | **23** | 384 combined columns reduced to 361 selected predictors |

#### Exact engineered columns removed

Monthly averages: `paybill_volume_monthly_avg`, `paybill_value_monthly_avg`, `merchantpay_volume_monthly_avg`, `merchantpay_value_monthly_avg`, `transfer_from_bank_volume_monthly_avg`, `transfer_from_bank_value_monthly_avg`, `mm_send_volume_monthly_avg`, `mm_send_value_monthly_avg`, `received_volume_monthly_avg`, `received_value_monthly_avg`, `deposit_volume_monthly_avg`, `deposit_value_monthly_avg`, `withdraw_volume_monthly_avg`, `withdraw_value_monthly_avg`.

Value-zero flags: `paybill_value_older3m_zero`, `merchantpay_value_older3m_zero`, `transfer_from_bank_value_older3m_zero`, `mm_send_value_older3m_zero`, `received_value_older3m_zero`, `deposit_value_older3m_zero`, `withdraw_value_older3m_zero`. The other removals were `balance_increasing_months` and `no_inflow_6m`.

![Figure 9: Feature matrix progression](assets/figures/fig09_feature_matrix_progression.png)

*Figure 9 (repeated for reference). Feature dimensionality before and after feature selection and encoding.*

The 356 numerical features had 122 highly correlated pairs with absolute correlation of at least 0.95. Examples included transfer-from-bank value and highest amount, balance standard deviation and range, and transaction volume and value. A follow-up exact linear relationship check found no exact linear relationships among the examined pairs. The correlated features were retained and assessed through model performance rather than automatically deleted.

### 5.8 Categorical Encoding and Final Model Matrix

Five categorical variables were transformed using OneHotEncoder with `handle_unknown="ignore"`, `drop="first"` and `sparse_output=False`. The encoder was fitted on the training data only and then applied to validation data.

| Categorical variable | Encoded indicator columns |
|---|---|
| gender | gender_M |
| region | Six region indicators; first category is the reference |
| smartphone | smartphone_Yes |
| segment | segment_LVC; segment_MVC |
| earning_pattern | earning_pattern_Monthly Earner; earning_pattern_Weekly Earner |

The fitted encoder produced 12 indicator columns. These were combined with 356 numerical features, resulting in 368 model inputs. The final matrices were 32,000 × 368 for training and 8,000 × 368 for validation. No missing values, duplicate columns or non-numeric model inputs were reported after encoding.

**Leakage control:** The encoder and subsequent transformations were learned from the training partition only. The same fitted encoder was reused for validation and test data; it was not refitted on those datasets.

### 5.9 Standardization Using StandardScaler

Standardization transforms each numerical feature to a scale based on its training mean and standard deviation. It is commonly useful for models whose optimisation or regularisation depends on feature magnitude, including linear models (Scikit-learn developers, n.d.-a).

#### Standard score transformation

\[
z = \frac{x-\mu}{\sigma}
\]

Here, x is the observed value, μ is the training mean and σ is the training standard deviation. StandardScaler was fitted on the 356 numerical training features and reused to transform validation features. The 12 one-hot encoded indicators were left unchanged.

![Figure 10: Scaling concepts](assets/figures/fig10_scaling_concepts.png)

*Figure 10. Illustrative example of how standardization, MinMax normalization and robust scaling transform a small set of values. This is a teaching illustration, not project customer data.*

#### Observed standardization checks

- Training numerical feature means were approximately zero.
- Training standard deviations were approximately 1.000016 when assessed using Pandas sample standard deviation.
- The slight difference from exactly one reflects the distinction between sample and population standard deviation calculations.
- The fitted scaler parameters were applied to validation data without refitting.

### 5.10 Normalization and Robust Scaling

#### A. MinMax normalization

\[
X_{\text{scaled}}=\frac{X-X_{\min}}{X_{\max}-X_{\min}}
\]

MinMaxScaler transforms each training feature to the requested interval, here zero to one. The minimum and maximum are learned from training data and reused for later datasets. The method is sensitive to extreme values and validation values can fall outside the training range if they exceed the fitted extrema (Scikit-learn developers, n.d.-b).

#### B. Robust scaling

\[
X_{\text{robust}}=\frac{X-\text{Median}}{\text{IQR}}
\]

RobustScaler centres a feature using its median and scales by its interquartile range (IQR). It is less sensitive to extreme observations than mean-and-standard-deviation scaling. Training feature medians were approximately zero and IQRs generally close to one. Robust-scaled values are not constrained to zero and one (Scikit-learn developers, n.d.-c).

#### C. Logistic Regression results by scaling method

| Scaler | Validation Log Loss | Validation ROC-AUC | Iterations |
|---|---:|---:|---:|
| RobustScaler | 0.319790 | 0.840625 | 5,857 |
| StandardScaler | 0.319841 | 0.840419 | 156 |
| MinMaxScaler | 0.325333 | 0.830614 | 167 |

![Figure 11: Scaling Log Loss](assets/figures/fig11_scaling_logloss.png)

*Figure 11. Logistic Regression validation Log Loss by scaling method.*

RobustScaler was marginally best on Log Loss and ROC-AUC, while StandardScaler achieved nearly identical performance with much faster convergence. MinMaxScaler was slightly weaker in this experiment.

Random Forest and HistGradientBoosting were trained on unscaled numerical inputs because tree split decisions are generally invariant to monotonic scale changes that preserve the ordering of values. The same unscaled feature preparation was therefore used for final test prediction.

---

# PHASE 3: MODEL DEVELOPMENT AND TRAINING

## 6. Logistic Regression Baseline Model

Logistic Regression was used as an interpretable baseline for the binary classification task. It models the probability of the positive class using a logistic function applied to a weighted combination of the input variables. It provides a useful reference point before evaluating more flexible tree-based methods (James et al., 2021; Pedregosa et al., 2011).

| Configuration item | Setting |
|---|---|
| Solver | lbfgs |
| Maximum iterations | 3,000 initially; RobustScaler run extended to 10,000 |
| Random state | 42 |
| Inputs | 356 scaled numerical features + 12 unchanged categorical indicators |

| Scaling method | Validation Log Loss | Validation ROC-AUC | Iterations |
|---|---:|---:|---:|
| RobustScaler | **0.319790** | **0.840625** | 5,857 |
| StandardScaler | 0.319841 | 0.840419 | 156 |
| MinMaxScaler | 0.325333 | 0.830614 | 167 |

![Figure 12: Scaling ROC-AUC](assets/figures/fig12_scaling_rocauc.png)

*Figure 12. Logistic Regression validation ROC-AUC by scaling method.*

RobustScaler produced the best validation metrics, but the advantage over StandardScaler was very small. StandardScaler converged much faster. Logistic Regression served as a baseline; its validation Log Loss and ROC-AUC were lower than those obtained by the later tree-based models.

---

## 7. Random Forest: Baseline and Class-Weight Experiments

Random Forest is an ensemble of decision trees trained on bootstrap samples and random subsets of features. Combining tree predictions can improve generalisation compared with a single tree (Breiman, 2001).

### Original Random Forest configuration

| Parameter | Value |
|---|---|
| n_estimators | 300 |
| max_depth | None |
| min_samples_split | 5 |
| min_samples_leaf | 5 |
| max_features | sqrt |
| class_weight | None |
| random_state | 42 |
| n_jobs | -1 |

### Original performance

| Metric | Training | Validation |
|---|---:|---:|
| Log Loss | 0.143712 | 0.269578 |
| ROC-AUC | 0.998440 | 0.900467 |

The strong training scores and weaker validation scores indicated a meaningful generalisation gap and possible overfitting. Class weighting was then investigated because the positive class represented 15% of the data.

### Class-weight experiment

| Class weight | Train Log Loss | Validation Log Loss | Train ROC-AUC | Validation ROC-AUC |
|---|---:|---:|---:|---:|
| None | 0.143712 | **0.269578** | 0.998440 | 0.900467 |
| Balanced | 0.154027 | 0.286990 | 0.999319 | **0.900886** |
| Balanced subsample | 0.154093 | 0.287078 | 0.999284 | 0.900426 |

The balanced model had a marginally higher ROC-AUC, but the unweighted model produced the lowest validation Log Loss. The unweighted configuration was retained as the stronger candidate under the project weighting.

### 7.1 Random Forest Hyperparameter Tuning

RandomizedSearchCV sampled five hyperparameter combinations and evaluated each using three-fold StratifiedKFold on a 16,000-record subset of the training data. The search optimised negative Log Loss, equivalent to minimising Log Loss. Fifteen fits were completed (Scikit-learn developers, n.d.-d).

| Parameter | Search values |
|---|---|
| n_estimators | 100, 150 |
| max_depth | 8, 12, 16, 20 |
| min_samples_split | 5, 10, 20 |
| min_samples_leaf | 5, 10, 20 |
| max_features | sqrt, 0.5 |

| Candidate rank | Cross-validation Log Loss |
|---:|---:|
| 1 | **0.255954** |
| 2 | 0.257589 |
| 3 | 0.260390 |
| 4 | 0.276950 |
| 5 | 0.277758 |

#### Selected configuration

The best parameters were:

- n_estimators = 150
- max_depth = 16
- min_samples_split = 5
- min_samples_leaf = 10
- max_features = 0.5
- class_weight = None
- random_state = 42

Because the search used `refit=False`, the selected configuration was manually trained on all 32,000 training records.

#### Tuned model validation

| Metric | Training | Validation |
|---|---:|---:|
| Log Loss | 0.154249 | 0.250857 |
| ROC-AUC | 0.982253 | 0.907455 |

The tuned Random Forest improved on the original Random Forest on both validation Log Loss and ROC-AUC. It nevertheless remained behind the original HistGradientBoosting candidate.

---

## 8. HistGradientBoosting Development and Tuning

Gradient boosting builds an additive sequence of weak learners, where later learners reduce errors made by the existing ensemble (Friedman, 2001). HistGradientBoostingClassifier uses histogram-based feature binning to support efficient tree boosting and includes parameters controlling iterations, leaves, minimum leaf size, regularisation and early stopping (Scikit-learn developers, n.d.-e).

### Original HistGradientBoosting configuration

| Parameter | Value |
|---|---|
| learning_rate | 0.05 |
| max_iter | 200 |
| max_leaf_nodes | 31 |
| min_samples_leaf | 20 |
| l2_regularization | 1.0 |
| early_stopping | True |
| random_state | 42 |
| Iterations used | 138 |

| Metric | Training | Validation |
|---|---:|---:|
| Log Loss | 0.185610 | **0.244315** |
| ROC-AUC | 0.957699 | **0.912675** |

### HistGradientBoosting hyperparameter search

Six candidate configurations were evaluated using three-fold stratified cross-validation on a 16,000-record subset, resulting in 18 fits. The best cross-validation Log Loss was 0.248663.

The selected search parameters were:

- min_samples_leaf = 10
- max_leaf_nodes = 15
- max_iter = 150
- max_bins = 128
- learning_rate = 0.05
- l2_regularization = 1.0

| Tuned metric | Training | Validation |
|---|---:|---:|
| Log Loss | 0.211653 | 0.244917 |
| ROC-AUC | 0.938087 | 0.912607 |

The tuned model used all 150 iterations. Its validation results were slightly weaker than the original configuration, so the original model was retained.

---

# PHASE 4: MODEL EVALUATION, INTERPRETATION AND SELECTION

## 9. Final Model Comparison and Selection

| Model | Validation Log Loss | ROC-AUC | Brier | Average Precision |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 0.250857 | 0.907455 | 0.076150 | 0.693530 |
| **Original HistGradientBoosting** | **0.244315** | **0.912675** | **0.073911** | **0.707818** |
| Tuned HistGradientBoosting | 0.244917 | 0.912607 | 0.074046 | 0.706930 |

![Figure 13: Model comparison](assets/figures/fig13_model_comparison.png)

*Figure 13. Validation Log Loss and ROC-AUC for the three leading model candidates.*

### Selection decision

The original HistGradientBoosting model achieved the lowest validation Log Loss, highest ROC-AUC, lowest Brier Score and highest Average Precision among the evaluated candidates. It was therefore selected for final test prediction. Its validation performance is stronger than the alternatives, but the results do not constitute an external leaderboard score.

### Overfitting comparison

| Model | Train Log Loss | Validation Log Loss | Gap |
|---|---:|---:|---:|
| Tuned Random Forest | 0.154249 | 0.250857 | 0.096608 |
| Original HistGradientBoosting | 0.185610 | 0.244315 | 0.058705 |
| Tuned HistGradientBoosting | 0.211653 | 0.244917 | 0.033264 |

The tuned HistGradientBoosting had the smallest training-validation Log Loss gap, but the original version had slightly better validation metrics. The selection therefore prioritised the observed validation criteria rather than the smallest gap alone.

---

## 10. Feature Importance Analysis

Impurity-based feature importance was extracted from the tuned Random Forest. These scores explain the relative contribution of input features to the Random Forest tree-splitting process; they are not direct HistGradientBoosting importance scores and do not establish causal effects.

![Figure 14: Feature importance](assets/figures/fig14_feature_importance.png)

*Figure 14. Top ten impurity-based feature importance values from the tuned Random Forest.*

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | balance_recent_vs_older_pct_change | 0.165535 |
| 2 | inflow_recent_vs_older_pct_change | 0.148477 |
| 3 | inflow_recent3m_avg | 0.059038 |
| 4 | balance_recent_vs_older_change | 0.038012 |
| 5 | net_flow_recent3m_avg | 0.025176 |
| 6 | outflow_to_inflow_ratio_6m | 0.023957 |
| 7 | withdraw_value_older3m_avg | 0.019264 |
| 8 | inflow_recent_vs_older_change | 0.018601 |
| 9 | withdraw_value_recent_vs_older_change | 0.017832 |
| 10 | withdraw_value_recent3m_avg | 0.015610 |
| 11 | withdraw_value_6m_total | 0.014749 |
| 12 | net_flow_recent_vs_older_change | 0.012492 |
| 13 | outflow_recent3m_avg | 0.008250 |
| 14 | withdraw_volume_older3m_zero | 0.007601 |
| 15 | net_flow_proxy_6m | 0.007556 |
| 16 | outflow_recent_vs_older_pct_change | 0.007239 |
| 17 | withdraw_volume_older3m_avg | 0.006489 |
| 18 | withdraw_counterparties_older3m_avg | 0.006299 |
| 19 | balance_6m_std | 0.006292 |
| 20 | withdraw_active_months_older3m | 0.005704 |

The two leading features contributed approximately 31.40% of total impurity-based feature importance. Correlated variables can share importance, and importance scores describe model behaviour rather than causal influence.

---

## 11. Permutation Importance Analysis

Permutation importance was calculated on the validation set by shuffling one feature at a time, repeating the shuffle five times, and measuring the increase in validation Log Loss. A larger positive increase indicates that disrupting the feature reduces the model's predictive performance.

![Figure 15: Permutation importance](assets/figures/fig15_permutation_importance.png)

*Figure 15. Top ten permutation importance results; values represent mean increases in validation Log Loss.*

| Rank | Feature | Mean Log Loss increase | Std. dev. |
|---:|---|---:|---:|
| 1 | balance_recent_vs_older_pct_change | 0.082347 | 0.002039 |
| 2 | inflow_recent_vs_older_pct_change | 0.060440 | 0.001617 |
| 3 | inflow_recent3m_avg | 0.011084 | 0.000405 |
| 4 | balance_recent_vs_older_change | 0.009823 | 0.000633 |
| 5 | withdraw_value_older3m_avg | 0.008358 | 0.000637 |
| 6 | outflow_to_inflow_ratio_6m | 0.006976 | 0.000754 |
| 7 | net_flow_recent3m_avg | 0.006011 | 0.000528 |
| 8 | withdraw_volume_older3m_zero | 0.003485 | 0.000340 |
| 9 | inflow_recent_vs_older_change | 0.002839 | 0.000406 |
| 10 | withdraw_value_recent_vs_older_change | 0.002153 | 0.000234 |
| 11 | withdraw_volume_older3m_avg | 0.002135 | 0.000259 |
| 12 | withdraw_counterparties_older3m_avg | 0.002113 | 0.000251 |
| 13 | withdraw_value_recent3m_avg | 0.001911 | 0.000276 |
| 14 | withdraw_active_months_older3m | 0.001840 | 0.000258 |
| 15 | withdraw_value_6m_total | 0.001532 | 0.000244 |
| 16 | net_flow_recent_vs_older_change | 0.001434 | 0.000126 |
| 17 | net_flow_proxy_6m | 0.001182 | 0.000170 |
| 18 | outflow_recent3m_avg | 0.000423 | 0.000175 |
| 19 | outflow_recent_vs_older_pct_change | 0.000271 | 0.000178 |
| 20 | balance_6m_std | 0.000084 | 0.000238 |

The top two features were consistently influential. The small standard deviations for their five repetitions show stable permutation results in this validation experiment. Correlated features can still retain similar information after an individual feature is shuffled.

---

## 12. Business Interpretation of Leading Predictors

### 12.1 Account balance trend

![Figure 16: Balance quintile stress](assets/figures/fig16_balance_quintile_stress.png)

*Figure 16. Observed stress rate by quintile of balance_recent_vs_older_pct_change.*

| Group | Median change | Customers | Stress rate |
|---|---:|---:|---:|
| Largest decline | -0.447729 | 1,600 | 37.25% |
| Decline | -0.221490 | 1,600 | 15.25% |
| Near no change | -0.002739 | 1,600 | 7.00% |
| Increase | 0.270976 | 1,600 | 7.00% |
| Largest increase | 0.803963 | 1,600 | 8.50% |

The first group, representing customers with the greatest declines in average account balances, had an observed stress rate of 37.25%. The fifth group had an observed stress rate of 8.50%.

This represents a difference of 28.75 percentage points.

**Business finding:** Customers whose recent account balances declined considerably relative to their older balances had substantially higher observed rates of liquidity stress.

The relationship was not perfectly linear, as the highest-increase group had a slightly higher stress rate than groups three and four.

### 12.2 Incoming transaction trend

![Figure 17: Inflow quintile stress](assets/figures/fig17_inflow_quintile_stress.png)

*Figure 17. Observed stress rate by quintile of inflow_recent_vs_older_pct_change.*

| Group | Median change | Customers | Stress rate |
|---|---:|---:|---:|
| Largest decline | -0.660112 | 1,600 | 36.00% |
| Decline | -0.329318 | 1,600 | 15.75% |
| Near no change | 0.000000 | 1,600 | 9.44% |
| Increase | 0.505579 | 1,600 | 7.06% |
| Largest increase | 1.977713 | 1,600 | 6.75% |

The first group had an observed stress rate of 36.00%, compared with 6.75% in the fifth group.

This represents a difference of 29.25 percentage points.

**Business finding:** Customers whose incoming transaction values declined substantially compared with their older activity had higher observed rates of liquidity stress.

Both analyses provide consistent evidence that recent reductions in customer account balances and incoming transaction values are associated with future liquidity stress.

These findings suggest that financial institutions may benefit from monitoring behavioural changes rather than relying exclusively on static customer profiles or isolated monthly transaction totals.

Such indicators could support early-warning systems that identify customers who may benefit from financial support.

However, these relationships do not prove that declining transaction activity or account balances directly cause financial hardship.

---

## 13. Probability Calibration and Brier Score

Probability calibration was evaluated to understand whether the model's predicted probabilities aligned with the actual observed liquidity stress rates.

Calibration is particularly important because the project uses Log Loss as its most heavily weighted evaluation metric.

The selected original HistGradientBoosting model was evaluated using ten quantile-based groups.

### 13.1 HistGradientBoosting Calibration Results

![Figure 18: Calibration curve](assets/figures/fig18_calibration_curve.png)

*Figure 18. Calibration curve comparing mean predicted risk and observed stress rate across ten quantile groups.*

| Group | Mean predicted risk | Actual stress rate |
|---:|---:|---:|
| 1 | 0.005524 | 0.001250 |
| 2 | 0.007621 | 0.007500 |
| 3 | 0.011051 | 0.006250 |
| 4 | 0.017501 | 0.011250 |
| 5 | 0.028274 | 0.026250 |
| 6 | 0.050525 | 0.055000 |
| 7 | 0.091966 | 0.098750 |
| 8 | 0.169134 | 0.180000 |
| 9 | 0.336215 | 0.373750 |
| 10 | 0.721645 | 0.740000 |

The model showed reasonable alignment between predicted probabilities and observed outcomes, although calibration was not perfect.

For example, the eighth group had a predicted risk of approximately 16.91% and an actual stress rate of 18%.

The highest-risk group had a predicted probability of approximately 72.16%, compared with an actual stress rate of 74%.

The model slightly underestimated the actual stress rate among several higher-risk groups. Some lower-risk groups showed overprediction.

Overall, the calibration results indicated useful probability prediction performance.

### 13.2 Brier Score comparison

![Figure 19: Brier Score comparison](assets/figures/fig19_brier_comparison.png)

*Figure 19. Brier Score for the constant-probability baseline and selected HistGradientBoosting model.*

The selected model achieved a Brier Score of **0.073911**.

A baseline model was also evaluated by assigning every validation customer the same probability as the observed validation stress rate. The validation stress rate was 15%.

| Model | Brier Score |
|---|---:|
| Constant-probability baseline | 0.127500 |
| Selected HistGradientBoosting | **0.073911** |

The selected model achieved a 42.03% reduction in Brier Score compared with the baseline.

This demonstrates that the model's predicted probabilities contain substantially more useful information than assigning the same risk probability to every customer.

The Brier Score measures overall probabilistic prediction accuracy and is not exclusively a calibration measure.

---

## 14. Classification Threshold Evaluation: HistGradientBoosting

Threshold analysis converts predicted probabilities into binary classifications for operational interpretation. It does not change the probability predictions used for Log Loss and ROC-AUC.

The validation set contained 1,200 stress cases and 6,800 non-stress cases.

![Figure 20: HistGradientBoosting threshold metrics](assets/figures/fig20_hgb_threshold_metrics.png)

*Figure 20. Precision, recall and F1-score across the seven tested HistGradientBoosting thresholds.*

### 14.1 HistGradientBoosting threshold results

| Threshold | Flagged | TP | FP | TN | FN | Precision | Recall | Specificity | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 2,669 | 1,056 | 1,613 | 5,187 | 144 | 0.3957 | 0.8800 | 0.7628 | 0.5459 |
| 0.15 | 2,138 | 1,003 | 1,135 | 5,665 | 197 | 0.4691 | 0.8358 | 0.8331 | 0.6010 |
| 0.20 | 1,762 | 929 | 833 | 5,967 | 271 | 0.5272 | 0.7742 | 0.8775 | 0.6273 |
| 0.25 | 1,498 | 857 | 641 | 6,159 | 343 | 0.5721 | 0.7142 | 0.9057 | 0.6353 |
| 0.30 | 1,287 | 800 | 487 | 6,313 | 400 | 0.6216 | 0.6667 | 0.9284 | **0.6433** |
| 0.40 | 988 | 678 | 310 | 6,490 | 522 | 0.6862 | 0.5650 | 0.9544 | 0.6197 |
| 0.50 | 778 | 583 | 195 | 6,605 | 617 | **0.7494** | 0.4858 | **0.9713** | 0.5895 |

The threshold of 0.30 achieved the highest F1-score (0.6433) among those tested. Threshold 0.10 achieved the highest recall (0.88), while threshold 0.50 achieved the highest precision (0.7494).

![Figure 23: Confusion matrix](assets/figures/fig23_confusion_matrix.png)

*Figure 23. Confusion matrix for HistGradientBoosting at threshold 0.30.*

### 14.2 Random Forest Threshold Results and Comparison

| Threshold | Flagged | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 2,960 | 1,086 | 1,874 | 114 | 0.3669 | 0.9050 | 0.5221 |
| 0.15 | 2,407 | 1,026 | 1,381 | 174 | 0.4263 | 0.8550 | 0.5689 |
| 0.20 | 1,981 | 954 | 1,027 | 246 | 0.4816 | 0.7950 | 0.5998 |
| 0.25 | 1,628 | 875 | 753 | 325 | 0.5375 | 0.7292 | 0.6188 |
| 0.30 | 1,352 | 804 | 548 | 396 | 0.5947 | 0.6700 | 0.6301 |
| 0.40 | 958 | 649 | 309 | 551 | 0.6775 | 0.5408 | 0.6015 |
| 0.50 | 716 | 540 | 176 | 660 | 0.7542 | 0.4500 | 0.5637 |

![Figure 21: Customers flagged](assets/figures/fig21_customers_flagged.png)

*Figure 21. Number of customers flagged by HistGradientBoosting at each threshold.*

![Figure 22: Threshold F1 comparison](assets/figures/fig22_threshold_f1_comparison.png)

*Figure 22. F1-score comparison between tuned Random Forest and original HistGradientBoosting.*

HistGradientBoosting produced a higher F1-score at every matched threshold. At 0.30 it produced 487 false positives and 800 true positives, compared with 548 false positives and 804 true positives for Random Forest. Average Precision for HistGradientBoosting was 0.707818, compared with 0.693530 for Random Forest.

### Threshold interpretation and business recommendation

A threshold of 0.30 provides the best observed balance of precision and recall among the tested HistGradientBoosting thresholds.

However, lower thresholds may be preferable when the priority is to identify more potentially vulnerable customers, even at the cost of additional false alerts.

A higher threshold may be more appropriate when an institution wants to reduce unnecessary interventions and has limited support capacity.

The final operational threshold should reflect the costs of false positives and false negatives, the institution's support resources and the nature of the intervention.

The 0.30 threshold is a provisional recommendation, not a universal operational threshold.

**Important:** The competition evaluates Log Loss and ROC-AUC using predicted probabilities. The classification threshold does not replace or improve these probability-based scores. The original probabilities were retained for the final test predictions.

---

# PHASE 5: FINAL PREDICTION AND REPORTING

## 15. Test Dataset Preparation and Validation

A separate test dataset containing 30,000 customer records and 183 columns was loaded. It contained 182 original predictor features and one ID field, but no target variable. Therefore, the final test labels were unknown and outcome-based test metrics could not be calculated locally.

### Test data quality check

| Test data quality check | Observed result |
|---|---:|
| Dataset dimensions | 30,000 × 183 |
| Missing predictor columns | 0 |
| Unexpected columns | 0 |
| Duplicate records | 0 |
| Duplicate IDs | 0 |
| Missing values | 0 |
| Infinite numerical values | 0 |

### 15.1 Reproducing feature engineering

| Feature block | Test matrix |
|---|---:|
| Transaction aggregation | 30,000 × 56 |
| Transaction trends | 30,000 × 112 |
| Cash-flow proxies | 30,000 × 18 |
| Account balances | 30,000 × 16 |
| Combined pre-selection | 30,000 × 384 |
| After 23 feature removals | 30,000 × 361 |
| After One-Hot Encoding | 30,000 × 368 |

![Figure 25: Test prediction pipeline](assets/figures/fig25_test_pipeline.png)

*Figure 25. Test-data transformation pipeline, from raw records to predicted probabilities.*

The original fitted OneHotEncoder was reused. The test matrix was aligned to the training feature order and passed checks for 368 columns, zero missing values, zero infinite values, no non-numeric columns and no duplicate columns.

---

## 16. Final Predictions, Conclusion and Recommendations

### 16.1 Prediction generation and submission file

The selected original HistGradientBoosting model generated one positive-class probability for each of the 30,000 test records. Probabilities were retained as continuous values rather than converted into binary outcomes using the 0.30 threshold, because the project evaluation requires probability predictions.

| Prediction validation | Result |
|---|---:|
| Number of predictions | 30,000 |
| Minimum probability | 0.003750361 |
| Maximum probability | 0.990331580 |
| Average predicted risk | 0.150768503 |
| All probabilities finite | True |
| Probability range within 0–1 | Passed |
| Output shape | 30,000 × 2 |
| Unique IDs | 30,000 |
| Missing submission values | 0 |
| File size | 1,001.45 KB |

![Figure 24: Test prediction range](assets/figures/fig24_test_prediction_range.png)

*Figure 24. Minimum, mean and maximum of the 30,000 predicted probabilities; this is a range summary, not a frequency distribution.*

The file `mobile_money_test_predictions.csv` contains `ID` and `liquidity_stress_next_30d`. It passed final checks for ID order, uniqueness, missing values, column names and valid probabilities. The platform submission and external competition score have not yet been confirmed.

### 16.2 Conclusion

The project found that historical mobile money behaviour contains useful predictive information for identifying customers who may experience liquidity stress within 30 days.

The original HistGradientBoosting model was the strongest candidate on the validation data, with Log Loss 0.244315 and ROC-AUC 0.912675. Declines in account balances and incoming transaction values were strongly associated with higher observed stress rates in validation analysis.

### 16.3 Recommendations

- Monitor meaningful declines in balances and selected incoming transaction values as potential warning signals.
- Consider transaction frequency, withdrawal behaviour and cash-flow proxies together rather than using a single variable.
- Use predicted risk to prioritise supportive review, not automatic adverse action.
- Select operational thresholds based on the costs of missed cases, false alerts and available support capacity.
- Monitor model drift, subgroup performance and calibration before operational deployment.

### 16.4 Limitations

The target is imbalanced; the engineered cash-flow variables are category-based proxies; correlated features can affect importance interpretation; validation used one random hold-out split; temporal leakage and prediction cut-off assumptions require further confirmation; test labels were unavailable; and fairness, external validation and live monitoring remain outstanding.

The reported validation metrics must not be represented as the external competition score.

---

# ACADEMIC SOURCES AND TECHNICAL DOCUMENTATION

## References

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2

Breiman, L. (2001). Random forests. *Machine Learning, 45*, 5–32. https://doi.org/10.1023/A:1010933404324

Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An introduction to statistical learning: With applications in R* (2nd ed.). Springer.

Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. In *Proceedings of the 22nd International Conference on Machine Learning* (pp. 625–632). https://doi.org/10.1145/1102351.1102430

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Scikit-learn developers. (n.d.-a). StandardScaler: Standardize features by removing the mean and scaling to unit variance. *Scikit-learn API reference*. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html

Scikit-learn developers. (n.d.-b). MinMaxScaler: Transform features by scaling each feature to a given range. *Scikit-learn API reference*. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html

Scikit-learn developers. (n.d.-c). RobustScaler: Scale features using statistics that are robust to outliers. *Scikit-learn API reference*. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html

Scikit-learn developers. (n.d.-d). RandomizedSearchCV: Randomized search on hyperparameters. *Scikit-learn API reference*. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html

Scikit-learn developers. (n.d.-e). HistGradientBoostingClassifier. *Scikit-learn API reference*. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html

Scikit-learn developers. (n.d.-f). Model evaluation: Scoring parameter, metrics and scoring. *Scikit-learn user guide*. https://scikit-learn.org/stable/modules/model_evaluation.html

Scikit-learn developers. (n.d.-g). Probability calibration. *Scikit-learn user guide*. https://scikit-learn.org/stable/modules/calibration.html

### Project data materials

Training dataset, separate test dataset and accompanying data dictionary were supplied as project materials. Full source attribution, collection date, licence and sampling documentation were not included in the materials reviewed for this report. These details should be added if provided by the course or competition organiser.

### Reference and reporting note

Method references are cited in the relevant methodological sections. All model metrics, tables and empirical findings in this report were taken from the project analysis outputs. The chart labelled as an illustrative scaling example is explicitly identified as synthetic teaching data, not project observations.

---

# END OF REPORT

