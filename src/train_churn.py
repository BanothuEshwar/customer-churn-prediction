"""
Customer Churn Prediction Pipeline (IBM Telco Customer Churn Dataset)
Author: Banothu Eshwar (IIT Kharagpur)

End-to-end reproducible workflow:
1. Data cleaning & missing-value handling (7,043 customer records)
2. Domain feature engineering (5 analytical features)
3. Leakage-free preprocessing via ColumnTransformer & Pipeline
4. 5-fold Stratified Cross-Validation & held-out 20% test evaluation
   comparing Logistic Regression, Random Forest, and Gradient Boosting
5. Publication-ready EDA, ROC, Confusion Matrix, and Feature Importance plots
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10})

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FIG_DIR = BASE_DIR / "figures"
RES_DIR = BASE_DIR / "results"
MOD_DIR = BASE_DIR / "models"


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load raw Telco churn CSV and clean TotalCharges / target column."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    # Customers with tenure == 0 have blank TotalCharges; impute with 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 5 domain-specific customer behavior features."""
    out = df.copy()

    # 1. Tenure cohort buckets
    out["TenureGroup"] = pd.cut(
        out["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12m", "13-24m", "25-48m", "49-72m"],
    ).astype(str)

    # 2. Total active services count
    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    out["TotalServices"] = sum((out[c] == "Yes").astype(int) for c in service_cols)

    # 3. Average monthly spend over customer lifetime
    out["AvgMonthlySpend"] = out["TotalCharges"] / np.maximum(out["tenure"], 1)

    # 4. Recent billing pressure ratio (MonthlyCharges vs. lifetime average)
    out["ChargeRatio"] = out["MonthlyCharges"] / (out["AvgMonthlySpend"] + 1e-5)

    # 5. Automatic payment indicator
    out["HasAutoPay"] = out["PaymentMethod"].str.contains("automatic", case=False).astype(int)

    return out


def plot_eda(df: pd.DataFrame) -> None:
    """Generate clean EDA charts."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Churn Overview (Overall, Contract, Payment Method)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    churn_counts = df["Churn"].value_counts()
    axes[0].bar(churn_counts.index, churn_counts.values, color=["#2b6cb0", "#e53e3e"], width=0.55)
    axes[0].set_title("Overall Churn Distribution", fontweight="bold")
    axes[0].set_ylabel("Customer Count")
    for idx, val in enumerate(churn_counts.values):
        axes[0].text(idx, val + 80, f"{val:,}\n({val/len(df)*100:.1f}%)", ha="center", fontsize=9)
    axes[0].set_ylim(0, churn_counts.max() * 1.18)

    contract_churn = df.groupby("Contract")["ChurnFlag"].mean().sort_values(ascending=False) * 100
    axes[1].bar(contract_churn.index, contract_churn.values, color=["#e53e3e", "#dd6b20", "#38a169"], width=0.55)
    axes[1].set_title("Churn Rate by Contract Type", fontweight="bold")
    axes[1].set_ylabel("Churn Rate (%)")
    for idx, val in enumerate(contract_churn.values):
        axes[1].text(idx, val + 1.2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 52)

    pay_churn = df.groupby("PaymentMethod")["ChurnFlag"].mean().sort_values(ascending=True) * 100
    short_labels = [lbl.replace(" (automatic)", "\n(auto)") for lbl in pay_churn.index]
    axes[2].barh(short_labels, pay_churn.values, color="#3182ce", height=0.55)
    axes[2].set_title("Churn Rate by Payment Method", fontweight="bold")
    axes[2].set_xlabel("Churn Rate (%)")
    for idx, val in enumerate(pay_churn.values):
        axes[2].text(val + 0.8, idx, f"{val:.1f}%", va="center", fontsize=9)
    axes[2].set_xlim(0, 55)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_churn_overview.png")
    plt.close()

    # Figure 2: Tenure & Monthly Charges distributions
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    sns.histplot(data=df, x="tenure", hue="Churn", bins=24, kde=True, ax=axes[0],
                 palette={"No": "#2b6cb0", "Yes": "#e53e3e"}, alpha=0.55)
    axes[0].set_title("Customer Tenure Distribution by Churn", fontweight="bold")
    axes[0].set_xlabel("Tenure (Months)")

    sns.histplot(data=df, x="MonthlyCharges", hue="Churn", bins=24, kde=True, ax=axes[1],
                 palette={"No": "#2b6cb0", "Yes": "#e53e3e"}, alpha=0.55)
    axes[1].set_title("Monthly Charges Distribution by Churn", fontweight="bold")
    axes[1].set_xlabel("Monthly Charges ($)")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_tenure_monthly_charges.png")
    plt.close()


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train Logistic Regression, Random Forest, and Gradient Boosting with Stratified 5-Fold CV."""
    drop_cols = ["customerID", "Churn", "ChurnFlag"]
    X = df.drop(columns=drop_cols)
    y = df["ChurnFlag"]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    results = {}
    fitted_pipelines = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "cv_roc_auc": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "cv_f1": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_recall": round(float(cv_scores["test_recall"].mean()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm.tolist(),
        }

    # Plot Figure 3: ROC Curves
    plt.figure(figsize=(7.5, 5.2))
    colors = {"Logistic Regression": "#2b6cb0", "Random Forest": "#38a169", "Gradient Boosting": "#dd6b20"}
    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = results[name]["test_roc_auc"]
        plt.plot(fpr, tpr, lw=2.2, color=colors[name], label=f"{name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random Baseline")
    plt.title("ROC Curve Comparison (Held-Out 20% Test Set)", fontweight="bold")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_model_comparison_roc.png")
    plt.close()

    # Plot Figure 4: Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    for ax, (name, res) in zip(axes, results.items()):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"]
        )
        ax.set_title(f"{name}\nF1={res['test_f1']:.3f} | Recall={res['test_recall']:.3f}", fontweight="bold", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_confusion_matrices.png")
    plt.close()

    # Select best model by Test ROC-AUC
    best_name = max(results, key=lambda k: results[k]["test_roc_auc"])
    best_pipe = fitted_pipelines[best_name]
    MOD_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MOD_DIR / "best_churn_model.joblib")

    # Feature importance from Random Forest (interpretable non-linear importance)
    rf_pipe = fitted_pipelines["Random Forest"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    importances = rf_pipe.named_steps["clf"].feature_importances_
    fi_df = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(12)
    )

    plt.figure(figsize=(8.5, 4.8))
    sns.barplot(data=fi_df, x="importance", y="feature", color="#2b6cb0")
    plt.title("Top 12 Customer Churn Drivers (Random Forest Feature Importance)", fontweight="bold")
    plt.xlabel("Relative Importance")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_feature_importance.png")
    plt.close()

    # Key business EDA stats
    eda_stats = {
        "total_records": int(len(df)),
        "churned_customers": int(df["ChurnFlag"].sum()),
        "churn_rate_pct": round(float(df["ChurnFlag"].mean() * 100), 2),
        "month_to_month_churn_pct": round(float(df.loc[df["Contract"] == "Month-to-month", "ChurnFlag"].mean() * 100), 2),
        "two_year_churn_pct": round(float(df.loc[df["Contract"] == "Two year", "ChurnFlag"].mean() * 100), 2),
        "electronic_check_churn_pct": round(float(df.loc[df["PaymentMethod"] == "Electronic check", "ChurnFlag"].mean() * 100), 2),
        "fiber_optic_churn_pct": round(float(df.loc[df["InternetService"] == "Fiber optic", "ChurnFlag"].mean() * 100), 2),
        "first_year_churn_pct": round(float(df.loc[df["tenure"] <= 12, "ChurnFlag"].mean() * 100), 2),
        "top_features": fi_df.head(6)["feature"].tolist(),
        "best_model_by_roc_auc": best_name,
    }

    summary = {"dataset": eda_stats, "models": results}
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    df = engineer_features(df)
    plot_eda(df)
    summary = train_and_evaluate(df)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
