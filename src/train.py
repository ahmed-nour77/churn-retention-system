"""
Train, tune and compare churn classifiers on the snapshot datasets.

Models: Logistic Regression, KNN, Decision Tree, SVM (required)
        + Random Forest, Gradient Boosting, XGBoost (if installed) as stronger baselines.

Method
  1. Each model is a scikit-learn Pipeline (preprocessing + model), so the exact same
     transformations are applied in training and in production.
  2. A small hyperparameter grid per model is fitted on TRAIN and scored on VALID.
     Selection metric = PR-AUC (average precision): the right metric when only ~10% churn.
  3. The best version of each model is evaluated once on TEST (out-of-time, never used to choose).
  4. The overall winner gets a decision threshold chosen on VALID, is refitted on TRAIN+VALID,
     and is saved with its threshold to models/churn_model.joblib.

Run from the project root (after python src/features.py):
    python src/train.py
"""
import json
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET

try:
    from xgboost import XGBClassifier
except ImportError:          # XGBoost is optional
    XGBClassifier = None

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "model"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
SEED = 42
TOP_PCT = 0.10              # the retention team can contact the riskiest 10% of customers


# ---------------------------------------------------------------- data
def load_sets():
    return {n: pd.read_csv(DATA / f"{n}.csv") for n in ["train", "valid", "test", "scoring"]}


# ---------------------------------------------------------------- preprocessing
def preprocessor(scale=True):
    """One-hot for categories; median imputation (+ missing flag) for numbers; optional scaling."""
    num_steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if scale:
        num_steps.append(StandardScaler())
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", make_pipeline(*num_steps), NUMERIC),
    ])


# ---------------------------------------------------------------- candidate models
def candidates(pos_weight):
    """name -> (estimator, param grid, needs scaling, max training rows or None)"""
    c = {
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"C": [0.01, 0.1, 1.0]}, True, None),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [25, 75, 150], "weights": ["uniform", "distance"]}, True, None),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"max_depth": [4, 6, 8], "min_samples_leaf": [50, 200]}, False, None),
        # RBF-SVM training time grows ~quadratically with rows, so it is trained on a
        # stratified 12k sample and its scores are turned into probabilities (Platt scaling)
        "SVM (RBF)": (
            CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
                                   method="sigmoid", cv=3),
            {"estimator__C": [0.3, 1.0], "estimator__gamma": ["scale"]}, True, 12000),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED),
            {"max_depth": [8, 14], "min_samples_leaf": [10, 40]}, False, None),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(learning_rate=0.05, max_iter=400, early_stopping=True,
                                           validation_fraction=0.15, random_state=SEED),
            {"max_depth": [3, 5], "l2_regularization": [0.0, 1.0]}, False, None),
    }
    if XGBClassifier is not None:
        c["XGBoost"] = (
            XGBClassifier(n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="aucpr", n_jobs=-1, random_state=SEED),
            {"max_depth": [3, 5], "scale_pos_weight": [1.0, round(pos_weight, 1)]}, False, None)
    return c


def make_model(estimator, scale, params):
    est = clone(estimator).set_params(**params)
    return Pipeline([("prep", preprocessor(scale)), ("model", est)])


def sample(df, n):
    if n is None or len(df) <= n:
        return df
    part, _ = train_test_split(df, train_size=n, stratify=df[TARGET], random_state=SEED)
    return part


# ---------------------------------------------------------------- metrics
def top_k_metrics(y, p, pct=TOP_PCT):
    """If we contact the top pct riskiest customers: what share of them churn, and what share of
    all churners do we reach?"""
    k = int(np.ceil(len(p) * pct))
    top = np.argsort(-p)[:k]
    caught = y[top].sum()
    return {"precision_top10": caught / k, "recall_top10": caught / max(y.sum(), 1),
            "lift_top10": (caught / k) / y.mean()}


def evaluate(y, p, threshold=None):
    y, p = np.asarray(y), np.asarray(p)
    m = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
         "brier": brier_score_loss(y, p), **top_k_metrics(y, p)}
    if threshold is not None:
        pred = (p >= threshold).astype(int)
        m.update(threshold=threshold, accuracy=accuracy_score(y, pred),
                 balanced_accuracy=balanced_accuracy_score(y, pred),
                 precision=precision_score(y, pred, zero_division=0),
                 recall=recall_score(y, pred), f1=f1_score(y, pred), f2=fbeta_score(y, pred, beta=2))
    return {k: round(float(v), 4) for k, v in m.items()}


def best_threshold(y, p, beta=1):
    """Threshold that maximizes F1 on validation: the best balance between catching churners
    (recall) and not raising false alarms (precision)."""
    grid = np.unique(np.quantile(p, np.linspace(0.50, 0.995, 200)))
    scores = [fbeta_score(y, (p >= t).astype(int), beta=beta) for t in grid]
    return float(grid[int(np.argmax(scores))])


# ---------------------------------------------------------------- main loop
def tune_and_compare(sets, verbose=True):
    tr, va, te = sets["train"], sets["valid"], sets["test"]
    pos_weight = (tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum()
    results, tuning_log, fitted = [], [], {}

    for name, (est, grid, scale, max_rows) in candidates(pos_weight).items():
        fit_df = sample(tr, max_rows)
        best = None
        t0 = time.time()
        for values in product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            model = make_model(est, scale, params).fit(fit_df[FEATURES], fit_df[TARGET])
            p_va = model.predict_proba(va[FEATURES])[:, 1]
            score = average_precision_score(va[TARGET], p_va)
            tuning_log.append({"model": name, "params": json.dumps(params), "valid_pr_auc": round(score, 4)})
            if best is None or score > best[0]:
                best = (score, params, model, p_va)
        _, params, model, p_va = best
        thr = best_threshold(va[TARGET].values, p_va)
        p_te = model.predict_proba(te[FEATURES])[:, 1]
        row = {"model": name, "best_params": json.dumps(params), "train_rows": len(fit_df),
               "train_seconds": round(time.time() - t0, 1)}
        row.update({f"valid_{k}": v for k, v in evaluate(va[TARGET], p_va).items()})
        row.update({f"test_{k}": v for k, v in evaluate(te[TARGET], p_te, thr).items()})
        results.append(row)
        fitted[name] = (model, params, scale, max_rows, thr)
        if verbose:
            print(f"{name:<20} valid PR-AUC {row['valid_pr_auc']:.3f} | test PR-AUC {row['test_pr_auc']:.3f}"
                  f" | test ROC-AUC {row['test_roc_auc']:.3f} | {row['train_seconds']:>6.1f}s  {params}")

    comparison = pd.DataFrame(results).sort_values("valid_pr_auc", ascending=False).reset_index(drop=True)
    return comparison, pd.DataFrame(tuning_log), fitted


def risk_tiers(p, high, medium):
    return np.select([p >= high, p >= medium], ["High", "Medium"], default="Low")


def main():
    sets = load_sets()
    tr, va, te, sc = (sets[k] for k in ["train", "valid", "test", "scoring"])
    print(f"Train {len(tr):,} rows | valid {len(va):,} | test {len(te):,} | churn rate train {tr[TARGET].mean():.1%}\n")

    comparison, tuning_log, fitted = tune_and_compare(sets)
    OUT.mkdir(exist_ok=True)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    tuning_log.to_csv(OUT / "tuning_log.csv", index=False)

    # ---- winner = best validation PR-AUC (the test set is only reported, never used to choose)
    winner = comparison.iloc[0]["model"]
    model, params, scale, max_rows, thr = fitted[winner]
    est = candidates((tr[TARGET] == 0).sum() / (tr[TARGET] == 1).sum())[winner][0]

    # ---- refit on train + valid (more recent data) with the chosen settings, then score today's customers
    full = sample(pd.concat([tr, va]), max_rows)
    final = make_model(est, scale, params).fit(full[FEATURES], full[TARGET])
    p_sc = final.predict_proba(sc[FEATURES])[:, 1]
    medium = float(np.quantile(p_sc, 0.70))       # Medium = next 20% below the top 10%
    high = float(np.quantile(p_sc, 1 - TOP_PCT))   # High = top 10%
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "model_name": winner, "params": params, "threshold": thr,
                 "tier_cutoffs": {"high": high, "medium": medium}, "features": FEATURES,
                 "trained_on_snapshots": sorted(full["snapshot_date"].unique().tolist())},
                MODELS / "churn_model.joblib")

    preds = sc[["customer_id", "snapshot_date"]].copy()
    preds["churn_probability"] = p_sc.round(4)
    preds["predicted_churn"] = (p_sc >= thr).astype(int)
    preds["risk_tier"] = risk_tiers(p_sc, high, medium)
    preds = preds.sort_values("churn_probability", ascending=False)
    preds.to_csv(OUT / "predictions.csv", index=False)

    cols = ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_accuracy",
            "test_balanced_accuracy", "test_recall", "test_precision", "test_f1", "test_recall_top10"]
    print("\nModel comparison (sorted by validation PR-AUC):")
    print(comparison[cols].to_string(index=False))
    print(f"\nWinner: {winner}  |  decision threshold {thr:.3f} (max F1 on validation)")
    print(f"Saved model to {MODELS / 'churn_model.joblib'}")
    print(f"Scored {len(preds):,} active customers -> outputs/predictions.csv")
    print(preds["risk_tier"].value_counts().reindex(["High", "Medium", "Low"]).to_string())


if __name__ == "__main__":
    main()
