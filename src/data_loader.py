"""Cached data loading, model training/scoring, and filter helpers."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from .data_generator import load_or_generate
from .preprocessing import build_model_frame, get_feature_target
from .model import train_models, save_model, score_customers, get_feature_importance, save_model_bundle, load_model_bundle
from .insights import generate_insights

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
BUNDLE_PATH = ROOT / "models" / "model_bundle.joblib"


@st.cache_data(show_spinner="Loading data...")
def get_data():
    data = load_or_generate(DATA_DIR, n_customers=30000, seed=42)
    # parse dates
    data["monthly_activity"]["month_start"] = pd.to_datetime(data["monthly_activity"]["month_start"])
    data["network_time"]["date"] = pd.to_datetime(data["network_time"]["date"])
    return data


@st.cache_resource(show_spinner="Training/loading churn model...")
def get_model_bundle(_customers: pd.DataFrame, _monthly: pd.DataFrame):
    df = build_model_frame(_customers, _monthly)
    X, y = get_feature_target(df)
    if BUNDLE_PATH.exists():
        try:
            saved = load_model_bundle(BUNDLE_PATH)
            if isinstance(saved, dict) and "final_model" in saved and "results" in saved:
                feat_imp = get_feature_importance(saved["final_model"])
                return saved, feat_imp, df
        except Exception:
            pass

    res = train_models(X, y, random_state=42)
    save_model(res["final_model"], MODEL_PATH)
    bundle = {
        "results": res["results"],
        "final_name": res["final_name"],
        "final_model": res["final_model"],
    }
    save_model_bundle(bundle, BUNDLE_PATH)
    feat_imp = get_feature_importance(res["final_model"])
    return bundle, feat_imp, df


@st.cache_data(show_spinner="Scoring active customers...")
def get_scored_customers(_model_frame: pd.DataFrame, _model):
    """Score a pre-built model frame (avoids rebuilding features a second time)."""
    X, _ = get_feature_target(_model_frame)
    probs = score_customers(_model, X)
    df = _model_frame.copy()
    df["churn_probability"] = probs
    df["risk_level"] = pd.cut(df["churn_probability"], bins=[-0.001, 0.30, 0.60, 1.001], labels=["Low Risk", "Medium Risk", "High Risk"])
    df["revenue_at_risk"] = df["avg_monthly_revenue"] * df["churn_probability"]
    return df


@st.cache_data(show_spinner="Generating business insights...")
def get_insights(_customers, _monthly, _network, _scored):
    return generate_insights(_customers, _monthly, _network, _scored)


def apply_filters(customers: pd.DataFrame, monthly: pd.DataFrame, network: pd.DataFrame, scored: pd.DataFrame, f: dict):
    # Filter lazily: only materialise a new frame when a filter actually applies.
    # With default filters this returns the original frames untouched, avoiding
    # three large DataFrame copies on every page navigation.
    c = customers
    m = monthly
    n = network
    s = scored if scored is not None else None

    if f.get("month") and f["month"] != "All Months":
        m = m[m["month"] == f["month"]]
        n = n[n["month"] == f["month"]]
    if f.get("state") and f["state"] != "All States":
        c = c[c["state"] == f["state"]]
        m = m[m["state"] == f["state"]]
        n = n[n["state"] == f["state"]]
        if s is not None:
            s = s[s["state"] == f["state"]]
    if f.get("city") and f["city"] != "All Cities":
        c = c[c["city"] == f["city"]]
        m = m[m["city"] == f["city"]]
        if s is not None:
            s = s[s["city"] == f["city"]]
    if f.get("device_type") and f["device_type"] != "All Devices":
        c = c[c["device_type"] == f["device_type"]]
        m = m[m["device_type"] == f["device_type"]]
        n = n[n["device_type"] == f["device_type"]]
        if s is not None:
            s = s[s["device_type"] == f["device_type"]]
    if f.get("subscription_type") and f["subscription_type"] != "All Subscriptions":
        c = c[c["subscription_type"] == f["subscription_type"]]
        m = m[m["subscription_type"] == f["subscription_type"]]
        if s is not None:
            s = s[s["subscription_type"] == f["subscription_type"]]
    if f.get("customer_status") and f["customer_status"] != "All Statuses":
        c = c[c["churn_status"] == f["customer_status"]]
        if s is not None:
            s = s[s["churn_status"] == f["customer_status"]]
    if f.get("risk_level") and f["risk_level"] != "All Risk Levels" and s is not None:
        s = s[s["risk_level"].astype(str) == f["risk_level"]]
        c = c[c["customer_id"].isin(s["customer_id"])]
        m = m[m["customer_id"].isin(s["customer_id"])]
    if f.get("time_period") and f["time_period"] != "All Periods":
        n = n[n["time_period"] == f["time_period"]]

    # keep scored aligned to filtered customers where appropriate
    if s is not None:
        s = s[s["customer_id"].isin(c["customer_id"])]
    return c, m, n, s
