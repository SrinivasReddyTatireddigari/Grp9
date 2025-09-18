#!/usr/bin/env python3
# train_all.py

import argparse, json, os, time, warnings
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, classification_report, roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore", category=UserWarning)

# ---------- CLI ----------

def parse_args():
    ap = argparse.ArgumentParser(description="Train regression, classification, and clustering models.")
    ap.add_argument("--data-expenses", default="../data/profile/personal_finance_expenses.csv")
    ap.add_argument("--data-tracker", default="../data/profile/personal_finance_tracker_dataset.csv")
    ap.add_argument("--data-budget", default="../data/budget/Budget.csv")
    ap.add_argument("--models-dir", default="../models")
    ap.add_argument("--reports-dir", default="../reports")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--run-expenses-reg", action="store_true", default=True)
    ap.add_argument("--run-tracker-reg", action="store_true", default=True)
    ap.add_argument("--run-tracker-clf", action="store_true", default=True)
    ap.add_argument("--run-tracker-stress", action="store_true", default=True)
    ap.add_argument("--run-cluster", action="store_true", default=True)
    return ap.parse_args()

# ---------- IO ----------

def ensure_dirs(models_dir: str, reports_dir: str):
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{reports_dir}/expenses").mkdir(parents=True, exist_ok=True)
    Path(f"{reports_dir}/tracker").mkdir(parents=True, exist_ok=True)
    Path(f"{reports_dir}/cluster").mkdir(parents=True, exist_ok=True)
    Path(f"{reports_dir}/budget").mkdir(parents=True, exist_ok=True)

def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# ---------- Expenses: Desired_Savings Regression ----------

def train_expenses_regression(csv_path: str, models_dir: str, reports_dir: str, seed: int, test_size: float):
    df = pd.read_csv(csv_path)

    expense_cols = [
        "Rent","Loan_Repayment","Insurance","Groceries","Transport","Eating_Out",
        "Entertainment","Utilities","Healthcare","Education","Miscellaneous"
    ]
    df["total_expenses"] = df[expense_cols].sum(axis=1)
    df["estimated_savings"] = df["Income"] - df["total_expenses"]

    y = df["Desired_Savings"]
    drop_cols = ["Disposable_Income","estimated_savings"] + [c for c in df.columns if "Potential_Savings" in c] + ["Desired_Savings"]
    X = df.drop(columns=drop_cols)
    X = pd.get_dummies(X, columns=["Occupation","City_Tier"], dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test))
    }

    joblib.dump(model, f"{models_dir}/desired_savings_reg.pkl")
    joblib.dump(list(X.columns), f"{models_dir}/desired_savings_columns.pkl")
    save_json(report, f"{reports_dir}/expenses/desired_savings_metrics.json")

# ---------- Tracker: Actual_Savings Regression ----------

def train_tracker_regression(csv_path: str, models_dir: str, reports_dir: str, seed: int, test_size: float):
    df = pd.read_csv(csv_path)

    target = "actual_savings"
    drop_cols = ["user_id","date","savings_goal_met",target]
    X = df.drop(columns=drop_cols)
    y = df[target]

    cat_cols = ["financial_scenario","income_type","category","cash_flow_status","financial_stress_level"]
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test))
    }

    joblib.dump(model, f"{models_dir}/actual_savings_reg.pkl")
    joblib.dump(list(X.columns), f"{models_dir}/actual_savings_columns.pkl")
    save_json(report, f"{reports_dir}/tracker/actual_savings_metrics.json")

# ---------- Tracker: Binary Classification (savings_goal_met) ----------

def train_tracker_goal_classifier(csv_path: str, models_dir: str, reports_dir: str, seed: int, test_size: float):
    df = pd.read_csv(csv_path)

    y = df["savings_goal_met"].astype(int)

    feat_cols = [
        "monthly_income","monthly_expense_total","savings_rate","budget_goal",
        "credit_score","debt_to_income_ratio","loan_payment","investment_amount",
        "subscription_services","emergency_fund","transaction_count",
        "discretionary_spending","essential_spending","rent_or_mortgage",
        "financial_advice_score"
    ]
    cat_cols = ["financial_scenario","income_type","category","cash_flow_status"]
    X = df[feat_cols + cat_cols].copy()
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

    clf = LogisticRegression(max_iter=2000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:,1]
    report = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test))
    }

    joblib.dump(clf, f"{models_dir}/savings_goal_met_clf.pkl")
    joblib.dump(list(X.columns), f"{models_dir}/savings_goal_met_columns.pkl")
    save_json(report, f"{reports_dir}/tracker/savings_goal_met_metrics.json")

# ---------- Tracker: Multiclass Classification (financial_stress_level) ----------

def train_tracker_stress_classifier(csv_path: str, models_dir: str, reports_dir: str, seed: int, test_size: float):
    df = pd.read_csv(csv_path)

    y = df["financial_stress_level"].astype(str)

    num_cols = [
        "monthly_income","monthly_expense_total","savings_rate","budget_goal",
        "credit_score","debt_to_income_ratio","loan_payment","investment_amount",
        "subscription_services","emergency_fund","transaction_count",
        "discretionary_spending","essential_spending","rent_or_mortgage",
        "financial_advice_score"
    ]
    cat_cols = ["financial_scenario","income_type","category","cash_flow_status"]

    X = df[num_cols + cat_cols].copy()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", "passthrough", cat_cols)
    ])
    X = pd.get_dummies(X, columns=cat_cols, dtype=int)
    # After get_dummies, only numeric scaling remains necessary
    num_in_X = [c for c in X.columns if c in num_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_in_X),
        ("rest", "passthrough", [c for c in X.columns if c not in num_in_X])
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

    pipe = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=5000))
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test).max(axis=1)
    report = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test))
    }

    joblib.dump(pipe, f"{models_dir}/financial_stress_level_clf.pkl")
    joblib.dump(list(X.columns), f"{models_dir}/financial_stress_level_columns.pkl")
    save_json(report, f"{reports_dir}/tracker/financial_stress_level_metrics.json")

# ---------- Tracker: Clustering (k-means on 15 numeric) ----------

def train_tracker_clustering(csv_path: str, models_dir: str, reports_dir: str, seed: int, k: int):
    df = pd.read_csv(csv_path)

    cluster_features = [
        "monthly_income","monthly_expense_total","savings_rate","budget_goal",
        "credit_score","debt_to_income_ratio","loan_payment","investment_amount",
        "subscription_services","emergency_fund","transaction_count",
        "discretionary_spending","essential_spending","rent_or_mortgage",
        "financial_advice_score"
    ]
    X = df[cluster_features].copy()

    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Z)
    labels = km.predict(Z)

    df_out = df.copy()
    df_out["cluster"] = labels
    profiles = df_out.groupby("cluster")[cluster_features].mean().round(2)
    sizes = df_out["cluster"].value_counts().sort_index()
    profiles["size"] = sizes

    profiles.to_csv(f"{reports_dir}/cluster/cluster_profiles.csv")

    joblib.dump(scaler, f"{models_dir}/tracker_scaler.pkl")
    joblib.dump(km, f"{models_dir}/tracker_kmeans.pkl")

    report = {
        "k": int(k),
        "inertia": float(km.inertia_),
        "cluster_sizes": sizes.to_dict()
    }
    save_json(report, f"{reports_dir}/cluster/kmeans_metrics.json")

    personas_md = ["# Cluster Personas", ""]
    for c in sorted(profiles.index):
        row = profiles.loc[c]
        personas_md.append(f"## Cluster {c}")
        personas_md.append("")
        for f in cluster_features:
            personas_md.append(f"- {f}: {row[f]}")
        personas_md.append(f"- size: {int(row['size'])}")
        personas_md.append("")
    with open(f"{reports_dir}/cluster/cluster_personas.md", "w") as f:
        f.write("\n".join(personas_md))

# ---------- Budget summary ----------

def build_budget_summary(csv_path: str, reports_dir: str):
    try:
        df = pd.read_csv(csv_path)
        out = {
            "categories": df["Category"].tolist() if "Category" in df.columns else [],
            "total_budget": float(df["Budget"].sum()) if "Budget" in df.columns else 0.0,
            "rows": int(len(df))
        }
        save_json(out, f"{reports_dir}/budget/budget_summary.json")
    except Exception:
        pass

# ---------- Main ----------

def main():
    args = parse_args()
    ensure_dirs(args.models_dir, args.reports_dir)

    if args.run_expenses_reg:
        train_expenses_regression(args.data_expenses, args.models_dir, args.reports_dir, args.seed, args.test_size)

    if args.run_tracker_reg:
        train_tracker_regression(args.data_tracker, args.models_dir, args.reports_dir, args.seed, args.test_size)

    if args.run_tracker_clf:
        train_tracker_goal_classifier(args.data_tracker, args.models_dir, args.reports_dir, args.seed, args.test_size)

    if args.run_tracker_stress:
        train_tracker_stress_classifier(args.data_tracker, args.models_dir, args.reports_dir, args.seed, args.test_size)

    if args.run_cluster:
        train_tracker_clustering(args.data_tracker, args.models_dir, args.reports_dir, args.seed, args.k)

    build_budget_summary(args.data_budget, args.reports_dir)

    stamp = {
        "timestamp": int(time.time()),
        "models_dir": args.models_dir,
        "reports_dir": args.reports_dir,
        "seed": args.seed,
        "test_size": args.test_size,
        "k": args.k
    }
    save_json(stamp, f"{args.reports_dir}/run_metadata.json")

if __name__ == "__main__":
    main()
