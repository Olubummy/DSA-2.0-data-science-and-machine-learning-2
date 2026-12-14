# MOBILE MONEY-BASED EARLY DETECTION OF FINANCIAL HARDSHIP

### A Data Science and Machine Learning Approach to Predicting Customer Liquidity Stress

![Project](https://img.shields.io/badge/Project-Data%20Science%20%26%20Machine%20Learning-blue)
![Problem Type](https://img.shields.io/badge/Problem-Binary%20Classification-orange)
![Model](https://img.shields.io/badge/Selected%20Model-HistGradientBoostingClassifier-success)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 1. Project Overview

Financial hardship is an important challenge affecting individuals, households and businesses. Customers may experience declining financial resources, reduced incoming transactions, changing withdrawal behaviour and decreasing account balances before experiencing serious liquidity difficulties.

Mobile money platforms generate valuable information about customer financial behaviour through deposits, withdrawals, payments, transfers and account balances. These transaction patterns may provide early indicators of emerging financial pressure.

This project investigates whether historical mobile money transaction data can be used to identify early signs of financial hardship by predicting whether a customer is likely to experience **liquidity stress within the next 30 days**.

Using data science, exploratory data analysis and supervised machine learning, the project develops and evaluates predictive models that analyse six months of aggregated customer transaction behaviour.

The selected model, **HistGradientBoostingClassifier**, achieved a validation Log Loss of **0.244315** and ROC-AUC of **0.912675**.

The findings highlight the importance of monitoring recent declines in account balances and incoming transaction values as potential early-warning indicators of financial vulnerability.

## 2. Business Problem

Financial institutions often need to identify customers who may be approaching financial difficulty before the situation becomes severe.

Traditional approaches that rely primarily on historical account balances or static customer profiles may not adequately capture changes in financial behaviour.

This project addresses the following business question:

> **Can mobile money transactions be used to identify early signs of financial stress and predict whether a customer will experience liquidity stress within the next 30 days?**

### Proposed Solution

Develop a supervised machine learning classification system that uses customer demographic information, transaction activity, incoming and outgoing financial flows, and historical account balances to estimate the probability of future liquidity stress.

The resulting predictions could support financial institutions in identifying customers who may benefit from early financial assistance, review or other appropriate support.

## 3. Project Objectives

The project was designed to:

1. Understand the structure and characteristics of mobile money transaction data.
2. Assess data quality, consistency, missing values, duplicates and potential outliers.
3. Explore relationships between customer characteristics, transaction behaviour and financial hardship.
4. Perform data cleaning, transformation and feature engineering.
5. Develop meaningful features describing transaction activity, cash-flow behaviour and account balance trends.
6. Address class imbalance through appropriate evaluation and classification strategies.
7. Compare standardization, normalization and robust scaling techniques.
8. Develop and evaluate multiple machine learning classification models.
9. Apply hyperparameter tuning and cross-validation to improve model performance.
10. Evaluate models using Log Loss, ROC-AUC, Brier Score, Average Precision and classification metrics.
11. Interpret important predictive features and translate findings into business insights.
12. Generate and validate probability predictions for the unseen test dataset.

## 4. Project Information

| Item | Description |
|---|---|
| Project Title | Mobile Money-Based Early Detection of Financial Hardship |
| Project Group | Group 174 |
| Course | Data Science and Machine Learning |
| Institution | Incubator Hub |
| Instructor | Mr Isreal Odeajo |
| Contributors | Olubunmi Adesanmi, Kingsley Pharez Ubongabasi,Olaniyan Damilare Samuel |
| Problem Type | Supervised Binary Classification |
| Target Variable | `liquidity_stress_next_30d` |
| Selected Model | Original HistGradientBoostingClassifier |
| Primary Evaluation Metrics | Log Loss (60%) and ROC-AUC (40%) |
| Final Prediction File | `mobile_money_test_predictions.csv` |

## 5. Dataset Description

The project uses customer-level mobile money data containing six months of aggregated financial transaction history, customer profile information and average account balances.

The dataset consists of a labelled training dataset and a separate unlabelled test dataset.

### 5.1 Dataset Summary

| Dataset characteristic | Training Dataset | Test Dataset |
|---|---:|---:|
| Number of records | 40,000 | 30,000 |
| Number of columns | 184 | 183 |
| Predictor variables | 182 | 182 |
| Customer identifier | 1 | 1 |
| Target variable | 1 | Not available |
| Missing values | 0 | 0 |
| Duplicate records | 0 | 0 |

The training dataset contains 40,000 customer records, while the separate test dataset contains 30,000 records requiring probability predictions.

### 5.2 Dataset Feature Groups

The original 182 predictor variables were grouped into the following categories:

| Feature Group | Number of Features | Description |
|---|---:|---|
| Customer Profile | 7 | Age, gender, region, smartphone ownership, customer segment, earning pattern and ARPU |
| Transaction Activity | 1 | 90-day customer activity rate |
| Transaction Behaviour | 168 | Monthly transaction volumes, values, highest transaction amounts and counterparty information |
| Account Balances | 6 | Monthly average account balances |
| **Total** | **182** | Original predictors |

### 5.3 Target Variable

The prediction target is:

`liquidity_stress_next_30d`

| Target Value | Meaning |
|---|---|
| 0 | Customer does not experience liquidity stress within the next 30 days |
| 1 | Customer experiences liquidity stress within the next 30 days |

The task is formulated as a binary classification problem.

## 6. Project Methodology

The project followed a structured end-to-end data science and machine learning workflow.

### Phase 1: Problem Understanding and Data Understanding

The project began by defining the business problem, understanding the target variable and examining the structure of the available data.

Activities included:

- Identifying the business problem and prediction objective.
- Understanding the six-month transaction observation window.
- Examining the original dataset dimensions.
- Identifying numerical and categorical features.
- Understanding the training and test datasets.
- Separating customer identifiers and the target variable from model predictors.

### Phase 2: Data Inspection and Cleaning

Data quality assessments were performed to establish whether the original data required cleaning.

The following checks were completed:

| Data Quality Check | Result |
|---|---|
| Missing values | None identified |
| Duplicate records | None identified |
| Duplicate customer IDs | None identified |
| Negative numerical values | None identified |
| Invalid target values | None identified |
| Constant original predictors | None identified |
| Potential numerical outliers | Identified in selected financial variables |

Potential outliers were investigated rather than automatically removed because unusually high financial transactions may represent legitimate customer behaviour.

### Phase 3: Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distribution of the target variable and identify behavioural differences between customers experiencing liquidity stress and those who did not.

EDA covered:

- Target class distribution.
- Customer distribution by gender.
- Regional customer distribution.
- Customer segment analysis.
- Earning-pattern analysis.
- Numerical feature distributions.
- Class-specific median comparisons.
- Bank-transfer activity.
- Correlation analysis.
- Account balance behaviour.
- Incoming and outgoing transaction patterns.

#### Target Class Distribution

| Class | Number of Customers | Percentage |
|---|---:|---:|
| No Liquidity Stress (0) | 34,000 | 85% |
| Liquidity Stress (1) | 6,000 | 15% |
| **Total** | **40,000** | **100%** |

The dataset showed a 15% positive-class prevalence, indicating class imbalance.

This influenced the choice of evaluation metrics and the interpretation of classification performance.

### Phase 4: Feature Engineering

Feature engineering was a major part of the project. The aim was to transform the original six-month transaction history into meaningful indicators of customer financial behaviour.

A total of **202 new features** were generated.

| Feature Block | Number of Features | Purpose |
|---|---:|---|
| Transaction Aggregation | 56 | Summarises six-month transaction activity |
| Transaction Trends | 112 | Compares recent and older transaction behaviour |
| Cash-Flow Proxies | 18 | Captures incoming, outgoing and net-flow patterns |
| Account Balance Features | 16 | Measures balance levels, variations and trends |
| **Total** | **202** | Engineered features |

Key engineered features included:

- Six-month transaction totals.
- Average monthly transaction activity.
- Number of active transaction months.
- Recent-versus-older transaction changes.
- Incoming transaction value trends.
- Outgoing transaction value trends.
- Net cash-flow proxies.
- Outflow-to-inflow ratios.
- Recent and historical average account balances.
- Percentage changes in account balances.
- Balance variability and declining balance patterns.

The transaction trend features compared the most recent three months (M1–M3) with the older three months (M4–M6).

### Phase 5: Feature Selection and Data Preparation

Following feature engineering, redundant and constant features were removed.

| Feature Matrix Stage | Number of Features |
|---|---:|
| Original predictors | 182 |
| Engineered features added | 202 |
| Combined feature space | 384 |
| Redundant and constant features removed | 23 |
| Selected predictors | 361 |
| One-Hot Encoded categorical indicators | 12 |
| Final model inputs | **368** |

The final model matrix consisted of:

- 356 numerical features.
- 12 One-Hot Encoded categorical indicators.

The original customer identifier and target variable were excluded from model training.

### Phase 6: Class Imbalance Consideration

The training dataset contained 85% non-stress customers and 15% stress customers.

Because of this imbalance, accuracy alone was not considered sufficient to evaluate the models.

The project therefore emphasised:

- Log Loss.
- ROC-AUC.
- Average Precision.
- Brier Score.
- Precision.
- Recall.
- F1-score.
- Specificity.
- Confusion matrix analysis.

Random Forest class-weight experiments were also conducted to examine the effect of balanced class weighting.

### Phase 7: Standardization and Normalization

Three scaling techniques were evaluated during Logistic Regression development.

| Scaling Method | Validation Log Loss | Validation ROC-AUC |
|---|---:|---:|
| RobustScaler | 0.319790 | 0.840625 |
| StandardScaler | 0.319841 | 0.840419 |
| MinMaxScaler | 0.325333 | 0.830614 |

**RobustScaler** achieved the best Logistic Regression validation scores, although StandardScaler produced almost identical results and converged much faster.

The tree-based models were trained using unscaled numerical inputs.

### Phase 8: Model Development

Three principal classification approaches were developed and compared.

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification model |
| Random Forest Classifier | Ensemble learning and non-linear feature relationships |
| HistGradientBoostingClassifier | Gradient-boosted decision tree classification |

Both original and tuned versions of Random Forest and HistGradientBoosting were evaluated.

### Phase 9: Hyperparameter Tuning and Cross-Validation

Hyperparameter tuning was conducted using RandomizedSearchCV.

The search process investigated parameters such as:

- Number of estimators.
- Maximum tree depth.
- Minimum samples per split.
- Minimum samples per leaf.
- Maximum features.
- Learning rate.
- Maximum leaf nodes.
- Maximum iterations.
- L2 regularization.
- Maximum histogram bins.

Three-fold StratifiedKFold cross-validation was used during the reported randomized search experiments.

The tuning objective was to minimise Log Loss.

### Phase 10: Model Evaluation and Selection

The models were compared using their validation performance.

The project assigned the following evaluation weighting:

| Evaluation Metric | Weight |
|---|---:|
| Log Loss | 60% |
| ROC-AUC | 40% |

Additional evaluation included Brier Score, Average Precision, precision, recall, F1-score, calibration analysis and threshold comparisons.

### Phase 11: Model Interpretation

Feature importance and permutation importance were used to understand which variables contributed most to predictive performance.

Business interpretation focused particularly on account balance changes and incoming transaction trends.

### Phase 12: Final Prediction

The selected model was applied to the separate 30,000-record test dataset.

The final continuous probability predictions were saved in:

`mobile_money_test_predictions.csv`

The prediction file was checked for correct dimensions, unique identifiers, missing values, valid probabilities and output structure.

## 7. Model Performance and Results

Three leading model candidates were compared using the validation dataset.

### 7.1 Final Model Comparison

| Model | Log Loss | ROC-AUC | Brier Score | Average Precision |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 0.250857 | 0.907455 | 0.076150 | 0.693530 |
| **Original HistGradientBoosting** | **0.244315** | **0.912675** | **0.073911** | **0.707818** |
| Tuned HistGradientBoosting | 0.244917 | 0.912607 | 0.074046 | 0.706930 |

### 7.2 Selected Model

**Original HistGradientBoostingClassifier**

The original HistGradientBoosting model was selected because it achieved:

- The lowest validation Log Loss.
- The highest validation ROC-AUC.
- The lowest validation Brier Score.
- The highest Average Precision among the three leading candidates.

The model demonstrated the strongest overall validation performance under the project's evaluation criteria.

### 7.3 Classification Threshold Analysis

Several classification thresholds were evaluated to examine the trade-off between precision and recall.

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.10 | 0.3957 | 0.8800 | 0.5459 |
| 0.15 | 0.4691 | 0.8358 | 0.6010 |
| 0.20 | 0.5272 | 0.7742 | 0.6273 |
| 0.25 | 0.5721 | 0.7142 | 0.6353 |
| **0.30** | **0.6216** | **0.6667** | **0.6433** |
| 0.40 | 0.6862 | 0.5650 | 0.6197 |
| 0.50 | 0.7494 | 0.4858 | 0.5895 |

A threshold of **0.30** achieved the highest F1-score among the seven tested thresholds.

However, the final test predictions were retained as continuous probabilities rather than converted into binary classifications because the primary project evaluation uses probability-based metrics.

## 8. Key Findings and Business Insights

The feature importance analysis identified recent changes in account balances and incoming transaction values as particularly important predictive signals.

### 8.1 Account Balance Behaviour

Customers with the largest declines in recent account balances had an observed liquidity-stress rate of 37.25%.

Customers in the largest balance-increase group had an observed stress rate of 8.50%.

This represents a difference of 28.75 percentage points.

### 8.2 Incoming Transaction Behaviour

Customers with the largest declines in incoming transaction values had an observed stress rate of 36.00%.

Customers in the largest incoming-transaction increase group had an observed stress rate of 6.75%.

This represents a difference of 29.25 percentage points.

### 8.3 Main Business Insight

The findings suggest that changes in customer financial behaviour may provide more useful early-warning information than examining isolated transaction amounts alone.

In particular, significant reductions in incoming transaction values and account balances were associated with higher observed liquidity-stress rates.

These relationships are predictive associations and should not be interpreted as proof of causation.

## 9. Final Test Predictions

The selected HistGradientBoosting model was applied to the separate test dataset containing 30,000 customers.

| Prediction Validation | Result |
|---|---:|
| Number of predictions | 30,000 |
| Minimum predicted probability | 0.003750361 |
| Maximum predicted probability | 0.990331580 |
| Average predicted risk | 0.150768503 |
| Valid probability range | Passed |
| Missing predictions | 0 |
| Unique customer IDs | 30,000 |
| Output dimensions | 30,000 × 2 |

The final output file contains:

- `ID`
- `liquidity_stress_next_30d`

**Important:** The test dataset did not contain target labels. Therefore, external test-set accuracy, ROC-AUC and Log Loss have not been confirmed. The reported model performance refers to the validation dataset, not an external competition score.

## 10. Project Deliverables and Repository Contents

The project folder contains the supporting materials required to understand, reproduce and review the analysis.

| Project Deliverable | Format | Purpose |
|---|---|---|
| Project README | `.md` | Overview of the project, methodology and major findings |
| Detailed Technical Report | Document format | Formal documentation of the full project and its results |
| Jupyter Notebook | `.ipynb` | Executable analysis, data preparation, feature engineering, modelling and evaluation workflow |
| Notebook HTML Export | `.html` | Browser-readable version of the notebook, including rendered outputs and visualizations |
| Visualizations | Image files | Graphical presentations produced during EDA and model evaluation |
| Final Prediction File | `.csv` | Predicted probabilities for the 30,000 test records |

### Recommended Repository Organization

The following is an illustrative structure for organizing the project files. Keep the actual filenames and folder locations consistent with those in your repository.

```text
Financial-Stress-Prediction/
│
├── README.md
│
├── data/
│   ├── Train.csv
│   └── Test.csv
│
├── notebooks/
│   ├── Financial_Stress_Analysis.ipynb
│   └── Financial_Stress_Analysis.html
│
├── reports/
│   └── Financial_Stress_Technical_Report
│
├── assets/
│   └── figures/
│       ├── EDA visualizations
│       ├── Feature engineering visualizations
│       ├── Model comparison charts
│       └── Evaluation visualizations
│
└── outputs/
    └── mobile_money_test_predictions.csv
```

The notebook provides the analytical and computational workflow, while the HTML export provides a convenient way to review the executed notebook without opening Jupyter. The detailed report documents the methodology, interpretation, findings and recommendations.

## 11. Tools and Technologies

The project uses Python-based data science and machine learning workflows.

| Tool / Technology | Application |
|---|---|
| Python | Data analysis and model development |
| Jupyter Notebook | Interactive analysis and experimentation |
| Pandas | Data inspection, cleaning and manipulation |
| NumPy | Numerical calculations and feature transformations |
| Scikit-learn | Preprocessing, scaling, model training, tuning and evaluation |
| Matplotlib / Seaborn | Data visualizations and exploratory analysis |

## 12. Limitations

Despite the model's encouraging validation performance, several limitations should be considered.

1. **Class imbalance:** Only 15% of training records represented liquidity stress.
2. **Aggregated transaction data:** The dataset contains monthly summaries rather than complete transaction-level event histories.
3. **Cash-flow proxies:** Incoming and outgoing transaction features are category-based approximations and do not represent complete customer income or expenditure.
4. **Feature correlation:** Correlated features may distribute importance across related variables.
5. **Validation design:** The reported primary validation uses a random training-validation split and does not establish performance across future time periods.
6. **External validation:** The test dataset did not provide target labels, so final external predictive performance remains unknown.
7. **Fairness assessment:** Further subgroup performance and fairness analysis is necessary before operational use.
8. **Model monitoring:** Changes in customer behaviour and economic conditions could affect future model performance.

## 13. Recommendations for Future Improvement

The following improvements are recommended:

- Conduct temporal validation to assess model performance on future customer observations.
- Investigate more advanced approaches to customer transaction sequence modelling where timestamp-level data becomes available.
- Evaluate additional imbalance-handling techniques within a leakage-controlled validation process.
- Investigate probability calibration on separate validation data.
- Monitor changes in account balance and incoming transaction trends as potential early-warning indicators.
- Evaluate model performance across customer segments, gender and regions.
- Establish monitoring procedures for prediction drift and model degradation.
- Use predictions to support proportionate customer assistance and human review rather than automatic adverse financial decisions.

## 14. Conclusion

This project demonstrates the potential of mobile money transaction behaviour as a source of predictive information for identifying customers who may experience financial hardship.

Through data understanding, exploratory analysis, data preparation, feature engineering, model development, hyperparameter tuning, cross-validation and model interpretation, the project developed a predictive classification workflow capable of estimating the likelihood of liquidity stress within the next 30 days.

Among the models evaluated, the original HistGradientBoostingClassifier achieved the strongest validation performance, with Log Loss of **0.244315** and ROC-AUC of **0.912675**.

The analysis further revealed that declines in recent account balances and incoming transaction values were strongly associated with higher observed liquidity-stress rates.

These findings demonstrate how machine learning can contribute to the development of data-informed financial early-warning systems.

The model should, however, be treated as a decision-support tool rather than a replacement for human judgement. Further temporal validation, fairness assessment, external testing and operational monitoring are necessary before deployment.

## 15. Contributors

**Group 174 – Data Science and Machine Learning Capstone Project**

| Contributor | Role |
|---|---|
| Olubunmi Adesanmi | Project Contributor |
| Kingsley Pharez Ubongabasi | Project Contributor |

**Institution:** Incubator Hub  
**Lecturer / Supervisor:** Mr Isreal Adeajo

---

## 16. References

The full technical report contains the academic and technical references used throughout the project, including research and documentation on:

- Logistic Regression and supervised learning.
- Random Forest classification.
- Gradient boosting.
- ROC analysis and classification metrics.
- Precision-recall evaluation for imbalanced datasets.
- Probability calibration and Brier Score.
- Scikit-learn preprocessing and model evaluation.

Refer to the detailed technical report for the complete bibliography.

---

## 17. Responsible Use Statement

The model estimates the probability of a customer experiencing liquidity stress based on historical mobile money behaviour. Its predictions should be interpreted as risk indicators rather than definitive assessments of an individual's financial condition.

Any practical application should incorporate appropriate privacy protections, fairness monitoring, transparency, human review and customer safeguards.

**Project Focus:** Data Science | Machine Learning | Financial Analytics | Predictive Modelling | Customer Behaviour Analysis | Early-Warning Systems

**Project Group:** DataScience and ML Group 174  
**Institution:** Incubator Hub


