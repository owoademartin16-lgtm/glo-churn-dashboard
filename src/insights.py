"""Business insight generation for the Glo churn dashboard."""

from __future__ import annotations

import pandas as pd
import numpy as np


def _fmt_naira(v: float) -> str:
    av = abs(v)
    if av >= 1_000_000_000:
        return f"₦{v/1_000_000_000:.2f}B"
    if av >= 1_000_000:
        return f"₦{v/1_000_000:.1f}M"
    if av >= 1_000:
        return f"₦{v/1_000:.1f}K"
    return f"₦{v:,.0f}"


def generate_insights(customers: pd.DataFrame, monthly: pd.DataFrame, network_time: pd.DataFrame, scored: pd.DataFrame | None = None) -> dict:
    churned = customers[customers["churn_status"] == "Churned"]
    active = customers[customers["churn_status"] == "Active"]

    state_churn = customers.groupby("state").agg(
        customers=("customer_id", "count"),
        churned=("churn_status", lambda s: (s == "Churned").sum()),
        churn_rate=("churn_status", lambda s: (s == "Churned").mean()),
        revenue=("total_revenue", "sum"),
        avg_signal=("avg_signal_score", "mean"),
        avg_congestion=("avg_congestion_score", "mean"),
    ).reset_index()

    reason_counts = churned[churned["churn_reason"] != "Active"].groupby("churn_reason").agg(
        customers=("customer_id", "count"), revenue_lost=("avg_monthly_revenue", "sum")
    ).reset_index().sort_values("customers", ascending=False)

    device_stats = customers.groupby("device_type").agg(
        customers=("customer_id", "count"),
        churn_rate=("churn_status", lambda s: (s == "Churned").mean()),
        revenue=("total_revenue", "sum"),
    ).reset_index()

    sub_stats = customers.groupby("subscription_type").agg(
        customers=("customer_id", "count"),
        churn_rate=("churn_status", lambda s: (s == "Churned").mean()),
        revenue=("total_revenue", "sum"),
    ).reset_index()

    router = customers[customers["router_count"] > 0]
    router_sub = router.groupby("router_subscription").agg(
        customers=("customer_id", "count"), revenue=("total_revenue", "sum"), churn_rate=("churn_status", lambda s: (s=="Churned").mean())
    ).reset_index().sort_values("customers", ascending=False)

    hour_net = network_time.groupby("hour").agg(
        complaints=("network_complaints", "mean"),
        poor_signal=("signal_score", lambda s: (s > 0.6).mean()),
        congestion=("network_utilization_pct", "mean"),
    ).reset_index()
    dow_net = network_time.groupby("day_of_week").agg(
        poor_signal=("signal_score", lambda s: (s > 0.6).mean()),
    ).reset_index()

    worst_hour = int(hour_net.sort_values(["complaints","congestion"], ascending=False).iloc[0]["hour"])
    worst_dow = dow_net.sort_values("poor_signal", ascending=False).iloc[0]["day_of_week"]

    insights = {
        "highest_churn_state": state_churn.sort_values("churn_rate", ascending=False).iloc[0]["state"],
        "highest_churn_state_rate": float(state_churn.sort_values("churn_rate", ascending=False).iloc[0]["churn_rate"]),
        "lowest_churn_state": state_churn.sort_values("churn_rate", ascending=True).iloc[0]["state"],
        "lowest_churn_state_rate": float(state_churn.sort_values("churn_rate", ascending=True).iloc[0]["churn_rate"]),
        "highest_revenue_state": state_churn.sort_values("revenue", ascending=False).iloc[0]["state"],
        "biggest_churn_reason": reason_counts.iloc[0]["churn_reason"] if len(reason_counts) else "N/A",
        "biggest_churn_reason_pct": float(reason_counts.iloc[0]["customers"] / max(len(churned),1)) if len(reason_counts) else 0,
        "highest_churn_device": device_stats.sort_values("churn_rate", ascending=False).iloc[0]["device_type"],
        "highest_revenue_device": device_stats.sort_values("revenue", ascending=False).iloc[0]["device_type"],
        "most_popular_router_subscription": router_sub.iloc[0]["router_subscription"] if len(router_sub) else "N/A",
        "highest_risk_subscription": sub_stats.sort_values("churn_rate", ascending=False).iloc[0]["subscription_type"],
        "worst_network_hour": f"{worst_hour:02d}:00-{worst_hour:02d}:59",
        "worst_network_day": worst_dow,
        "worst_signal_state": state_churn.sort_values("avg_signal", ascending=False).iloc[0]["state"],
        "highest_congestion_state": state_churn.sort_values("avg_congestion", ascending=False).iloc[0]["state"],
        "highest_congestion_period": "Evening Peak (17:00-21:59)",
        "revenue_lost_to_churn": float(churned["avg_monthly_revenue"].sum()),
        "revenue_at_risk": float((scored["revenue_at_risk"].sum()) if scored is not None and "revenue_at_risk" in scored.columns else 0),
    }
    # refine highest congestion period from network_time
    period_cong = network_time.groupby("time_period")["network_utilization_pct"].mean().sort_values(ascending=False)
    if len(period_cong):
        insights["highest_congestion_period"] = period_cong.index[0]

    # revenue at risk by state from scored
    if scored is not None and "revenue_at_risk" in scored.columns:
        rar_state = scored.groupby("state")["revenue_at_risk"].sum().sort_values(ascending=False)
        insights["highest_revenue_at_risk_state"] = rar_state.index[0]
    else:
        insights["highest_revenue_at_risk_state"] = "N/A"

    # Narrative lines
    insights["narratives"] = [
        f"**{insights['highest_churn_state']}** has the highest churn rate at {insights['highest_churn_state_rate']*100:.1f}%, while **{insights['lowest_churn_state']}** is lowest at {insights['lowest_churn_state_rate']*100:.1f}%.",
        f"The leading churn reason is **{insights['biggest_churn_reason']}**, accounting for {insights['biggest_churn_reason_pct']*100:.1f}% of churned customers.",
        f"**{insights['highest_revenue_device']}** generates the most revenue; **{insights['highest_churn_device']}** shows the highest churn rate among device types.",
        f"The most popular router subscription is **{insights['most_popular_router_subscription']}** (calculated from generated data).",
        f"Network pressure peaks around **{insights['worst_network_hour']}**, with the highest congestion period in **{insights['highest_congestion_period']}**.",
        f"**{insights['worst_signal_state']}** shows the weakest signal profile; **{insights['highest_congestion_state']}** shows the highest congestion exposure.",
        f"Estimated monthly revenue lost to churn is **{_fmt_naira(insights['revenue_lost_to_churn'])}**; predicted revenue at risk is **{_fmt_naira(insights['revenue_at_risk'])}**.",
    ]
    return insights
