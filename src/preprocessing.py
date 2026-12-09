"""Preprocessing and feature engineering for churn modeling."""

from __future__ import annotations

import pandas as pd
import numpy as np

MODEL_FEATURES = [
    "age", "tenure_months", "state", "device_type", "device_count",
    "subscription_type", "avg_monthly_revenue", "avg_data_usage_gb",
    "avg_signal_score", "avg_download_speed_mbps", "avg_upload_speed_mbps",
    "avg_latency_ms", "avg_downtime_hours", "avg_dropped_call_rate",
    "total_network_complaints", "total_service_complaints",
    "avg_network_utilization_pct", "avg_congestion_score",
    "poor_signal_months", "peak_congestion_months", "monthly_usage_trend",
]

CATEGORICAL_FEATURES = ["state", "device_type", "subscription_type"]
NUMERIC_FEATURES = [f for f in MODEL_FEATURES if f not in CATEGORICAL_FEATURES]


def add_usage_trend(monthly_activity: pd.DataFrame) -> pd.DataFrame:
    """Compute per-customer usage trend (slope) over active months.

    Vectorized across all customers at once; a per-group ``apply`` here is orders
    of magnitude slower on large activity tables.
    """
    df = monthly_activity[monthly_activity["churn_status"] == "Active"]
    if df.empty:
        return pd.DataFrame({"customer_id": monthly_activity["customer_id"].unique(), "monthly_usage_trend": 0.0})

    grouped = df.groupby("customer_id", sort=False)
    dx = df["month_index"] - grouped["month_index"].transform("mean")
    dy = df["data_usage_gb"] - grouped["data_usage_gb"].transform("mean")

    numerator = (dx * dy).groupby(df["customer_id"], sort=False).sum()
    denominator = (dx * dx).groupby(df["customer_id"], sort=False).sum()
    slopes = (numerator / denominator.where(denominator != 0)).fillna(0.0)

    return slopes.rename("monthly_usage_trend").reset_index()


def build_model_frame(customers: pd.DataFrame, monthly_activity: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready customer frame with target and leakage-safe features."""
    trend = add_usage_trend(monthly_activity)
    df = customers.merge(trend, on="customer_id", how="left")
    df["monthly_usage_trend"] = df["monthly_usage_trend"].fillna(0.0)

    # Ensure required columns exist
    for col in MODEL_FEATURES:
        if col not in df.columns:
            df[col] = 0
    df["churn_target"] = (df["churn_status"] == "Churned").astype(int)
    return df


def get_feature_target(df: pd.DataFrame):
    X = df[MODEL_FEATURES].copy()
    y = df["churn_target"].copy()
    return X, y
