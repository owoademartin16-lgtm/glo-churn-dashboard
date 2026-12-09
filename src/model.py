"""Churn model training, evaluation, and scoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .preprocessing import MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _build_preprocessor():
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("num", num_pipe, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def train_models(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=20, class_weight="balanced_subsample",
            random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        cm = confusion_matrix(y_test, pred)
        results[name] = {
            "Accuracy": float(accuracy_score(y_test, pred)),
            "Precision": float(precision_score(y_test, pred, zero_division=0)),
            "Recall": float(recall_score(y_test, pred, zero_division=0)),
            "F1-score": float(f1_score(y_test, pred, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, proba)),
            "confusion_matrix": cm.tolist(),
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        }
        fitted[name] = pipe

    # Select final model: sensible balance with emphasis on churn recall.
    # Consider models with recall within 0.03 of best recall, then prefer higher ROC-AUC/F1.
    best_recall = max(v["Recall"] for v in results.values())
    candidates = [(n, v) for n, v in results.items() if v["Recall"] >= best_recall - 0.03]
    ranking = sorted(candidates, key=lambda kv: (kv[1]["ROC-AUC"], kv[1]["F1-score"], kv[1]["Recall"]), reverse=True)
    final_name = ranking[0][0]
    return {
        "results": results,
        "fitted_models": fitted,
        "final_name": final_name,
        "final_model": fitted[final_name],
        "X_test": X_test,
        "y_test": y_test,
    }


def get_feature_importance(model: Pipeline) -> pd.DataFrame:
    prep = model.named_steps["prep"]
    est = model.named_steps["model"]
    cat_names = prep.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names = list(cat_names) + NUMERIC_FEATURES

    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False).reset_index(drop=True)
    # Aggregate one-hot categories back to base feature for readability
    fi["base_feature"] = fi["feature"]
    for cat in CATEGORICAL_FEATURES:
        mask = fi["feature"].str.startswith(cat + "_")
        fi.loc[mask, "base_feature"] = cat
    agg = fi.groupby("base_feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    total = agg["importance"].sum()
    agg["importance_pct"] = (agg["importance"] / total * 100) if total else 0
    return agg


def save_model_bundle(bundle: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model_bundle(path: str | Path):
    return joblib.load(path)


def save_model(model: Pipeline, path: str | Path) -> None:
    # backward-compatible: save pipeline only
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path):
    return joblib.load(path)


def score_customers(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
