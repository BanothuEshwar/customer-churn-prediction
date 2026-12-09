# Customer Churn Prediction using Machine Learning

End-to-end machine learning and exploratory data analysis (EDA) pipeline built on the **IBM Telco Customer Churn** dataset (**7,043 customer records**) to predict customer attrition, quantify key churn drivers, and generate actionable retention strategies.

---

## Key Business Findings

- **Overall Churn Rate:** **26.54%** (1,869 of 7,043 customers churned).
- **Contract Lock-In Impact:** Month-to-month subscribers churn at **42.71%**, compared to just **2.83%** on two-year contracts (**15x lower**).
- **First-Year Vulnerability:** Customers in their first 12 months (`tenure <= 12`) exhibit a **47.44%** churn rate.
- **Payment Friction:** Electronic check payers churn at **45.29%**, significantly higher than automatic payment methods.
- **Service Tier Risk:** Fiber optic subscribers experience a **41.89%** churn rate, signaling potential pricing or service-quality friction.

![EDA Overview](figures/01_churn_overview.png)
![Tenure & Monthly Charges](figures/02_tenure_monthly_charges.png)

---

## Feature Engineering

Five domain-specific behavioral features were engineered prior to leakage-free `ColumnTransformer` preprocessing (`StandardScaler` + `OneHotEncoder`):

1. `TenureGroup` — Customer lifecycle cohort (`0-12m`, `13-24m`, `25-48m`, `49-72m`)
2. `TotalServices` — Count of active phone, security, backup, support, and streaming services
3. `AvgMonthlySpend` — Lifetime average monthly spend (`TotalCharges / max(tenure, 1)`)
4. `ChargeRatio` — Current monthly charge relative to lifetime average spend (detects billing increases)
5. `HasAutoPay` — Binary indicator for automatic bank transfer or credit card payment

---

## Model Comparison (5-Fold Stratified CV & 20% Held-Out Test Set)

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **0.8485** | **0.8447** | **80.41%** | **67.01%** | 51.60% | 0.5831 |
| **Random Forest (Balanced)** | 0.8460 | 0.8427 | 75.44% | 52.48% | **79.14%** | **0.6311** |
| **Logistic Regression (Balanced)** | 0.8459 | 0.8424 | 73.31% | 49.83% | **79.14%** | 0.6116 |

- **Best Overall Ranking & Accuracy:** **Gradient Boosting** (**80.41% accuracy**, **0.8447 ROC-AUC**, **67.01% precision**).
- **Best Retention-Focused Model:** **Balanced Random Forest** (**0.6311 F1-score**, **79.14% recall** — captures nearly 4 out of 5 churning customers for proactive retention outreach).

![ROC Curve Comparison](figures/03_model_comparison_roc.png)
![Confusion Matrices](figures/04_confusion_matrices.png)

---

## Top Churn Drivers

Random Forest feature importance identifies **tenure**, **TotalCharges**, **Contract type (Two year vs. Month-to-month)**, **Fiber optic internet service**, **MonthlyCharges**, and **AvgMonthlySpend** as the strongest predictors of customer attrition.

![Top Feature Importance](figures/05_feature_importance.png)

---

## Actionable Retention Recommendations

1. **First-Year Onboarding Incentives:** Target `0-12m` month-to-month customers (47.4% churn) with discounted 1-year contract upgrade offers during months 3–6.
2. **Auto-Pay Migration:** Offer small monthly billing credits to shift electronic check users (45.3% churn) onto automatic credit card or bank transfer payments.
3. **Fiber Optic Value Bundles:** Bundle TechSupport and OnlineSecurity add-ons for high-spend Fiber Optic customers (41.9% churn) to increase stickiness and reduce perceived price friction.

---

## Project Structure

```text
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # IBM Telco dataset (7,043 rows)
├── figures/                                    # Generated EDA & evaluation plots
├── models/
│   └── best_churn_model.joblib                 # Saved best Scikit-learn pipeline
├── notebooks/
│   └── customer_churn_prediction.ipynb         # Interactive walkthrough notebook
├── results/
│   └── metrics_summary.json                    # Verified CV & test metrics
├── src/
│   └── train_churn.py                          # Reproducible end-to-end script
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
python src/train_churn.py
```

Or explore interactively in Jupyter:

```bash
jupyter notebook notebooks/customer_churn_prediction.ipynb
```

## Author

**Banothu Eshwar** — B.Tech, IIT Kharagpur  
[GitHub](https://github.com/BanothuEshwar) | [LinkedIn](https://www.linkedin.com/in/eshwar-banothu-82708b24b/)
