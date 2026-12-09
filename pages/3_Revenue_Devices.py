from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui import inject_css, executive_header, kpi_strip, chart_panel, fmt_naira, fmt_pct, fmt_num, empty_guard, GLO_GREEN, DANGER, WARN, TEAL, ORANGE, COLOR_SEQ

fc = st.session_state.get("f_customers", pd.DataFrame())
fm = st.session_state.get("f_monthly", pd.DataFrame())
fs = st.session_state.get("f_scored", pd.DataFrame())
if empty_guard(fc):
    st.stop()

total_revenue = fc["total_revenue"].sum()
monthly_revenue = fm["monthly_revenue"].sum()
arpu = fc["avg_monthly_revenue"].mean() if len(fc) else 0
churned_rev = fc.loc[fc["churn_status"]=="Churned","avg_monthly_revenue"].sum()
active_scored = fs[fs["churn_status"]=="Active"] if len(fs) else fs
rev_at_risk = active_scored["revenue_at_risk"].sum() if "revenue_at_risk" in active_scored.columns else 0
router_rev = fc.loc[fc["router_count"]>0, "total_revenue"].sum()
sim_rev = fc.loc[fc["router_count"]==0, "total_revenue"].sum()

executive_header(
    "Revenue & <em>Devices</em>",
    "Commercial performance by device, subscription, state, and churn exposure.",
    pills=[
        f"<b>{fmt_num(len(fc))}</b> customers in scope",
        f"<b>{fmt_naira(total_revenue)}</b> total revenue",
        f"<b>{fmt_naira(arpu)}</b> ARPU",
        f"<b>{fmt_naira(rev_at_risk)}</b> revenue at risk",
    ],
    eyebrow="GLO NIGERIA · REVENUE INTELLIGENCE",
    icon="payments",
)

kpi_strip([
    {"label": "Total Revenue", "value": fmt_naira(total_revenue), "delta": "12-month total", "accent": GLO_GREEN},
    {"label": "ARPU", "value": fmt_naira(arpu), "delta": "Avg monthly revenue per customer", "accent": "#16A34A"},
    {"label": "Revenue Lost to Churn", "value": fmt_naira(churned_rev), "delta": "Monthly revenue from churned", "accent": DANGER},
    {"label": "Revenue at Risk", "value": fmt_naira(rev_at_risk), "delta": "Predicted monthly exposure", "accent": WARN},
    {"label": "Router Revenue", "value": fmt_naira(router_rev), "delta": f"SIM-only: {fmt_naira(sim_rev)}", "accent": ORANGE},
])

chart_cfg = {"displayModeBar": False, "responsive": True}
chart_h = 300

st.markdown("<div style='height:0.2rem'></div>", unsafe_allow_html=True)

# Row 1 — revenue trends
r1c1, r1c2 = st.columns(2, gap="small")
with r1c1:
    trend = fm.groupby(["month_index","month"], as_index=False)["monthly_revenue"].sum().sort_values("month_index")
    trend["rev_b"] = trend["monthly_revenue"] / 1e9
    fig = px.line(trend, x="month", y="rev_b", markers=True, title="12-Month Revenue Trend", labels={"rev_b":"Revenue (₦B)"})
    fig.update_traces(line_color=GLO_GREEN, marker=dict(color=GLO_GREEN, size=5), line_width=2.5)
    fig.update_yaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    fig.update_xaxes(tickangle=-30, tickvals=trend["month"][::3])
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r1c2:
    churned = fc[fc["churn_status"]=="Churned"]
    lost_by_month = churned.groupby("churn_month", as_index=False)["avg_monthly_revenue"].sum()
    trend2 = trend.merge(lost_by_month, left_on="month", right_on="churn_month", how="left").fillna(0)
    trend2["rev_b"] = trend2["monthly_revenue"] / 1e9
    trend2["lost_b"] = trend2["avg_monthly_revenue"] / 1e9
    fig = px.bar(trend2, x="month", y=["rev_b","lost_b"], barmode="group",
                 title="Revenue vs Churn Loss", labels={"value":"Revenue (₦B)","variable":"Metric"})
    fig.update_yaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    fig.update_xaxes(tickangle=-30, tickvals=trend2["month"][::3])
    new_names = {"rev_b":"Monthly Revenue", "lost_b":"Revenue Lost"}
    fig.for_each_trace(lambda t: t.update(name=new_names.get(t.name, t.name)))
    fig.update_traces(selector=dict(name="Monthly Revenue"), marker_color=GLO_GREEN)
    fig.update_traces(selector=dict(name="Revenue Lost"), marker_color=DANGER)
    chart_panel(fig, height=chart_h, config=chart_cfg, legend="bottom")
r2c1, r2c2 = st.columns(2, gap="small")
with r2c1:
    by_state = fc.groupby("state", as_index=False)["total_revenue"].sum().sort_values("total_revenue", ascending=False).head(5).sort_values("total_revenue", ascending=True)
    by_state["rev_b"] = by_state["total_revenue"] / 1e9
    fig = px.bar(by_state, x="rev_b", y="state", orientation="h", title="Top 5 States by Revenue", labels={"rev_b":"Revenue (₦B)"})
    fig.update_traces(marker_color=GLO_GREEN)
    fig.update_xaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    chart_panel(fig, height=chart_h, config=chart_cfg)

with r2c2:
    by_dev = fc.groupby("device_type", as_index=False).agg(revenue=("total_revenue","sum"), customers=("customer_id","count")).sort_values("revenue")
    by_dev["rev_b"] = by_dev["revenue"] / 1e9
    fig = px.bar(by_dev, x="rev_b", y="device_type", orientation="h", title="Revenue by Device", color="device_type", color_discrete_sequence=COLOR_SEQ, labels={"rev_b":"Revenue (₦B)"})
    fig.update_xaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    fig.update_layout(showlegend=False)
    chart_panel(fig, height=chart_h, config=chart_cfg)
r3c1, r3c2 = st.columns(2, gap="small")
with r3c1:
    by_sub = fc.groupby("subscription_type", as_index=False)["total_revenue"].sum().sort_values("total_revenue", ascending=True)
    by_sub["rev_b"] = by_sub["total_revenue"] / 1e9
    fig = px.bar(by_sub, x="rev_b", y="subscription_type", orientation="h", title="Revenue by Subscription", labels={"rev_b":"Revenue (₦B)"})
    fig.update_traces(marker_color=TEAL)
    fig.update_xaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r3c2:
    split = pd.DataFrame({"Segment":["Router Revenue","SIM-only Revenue"], "Revenue":[router_rev/1e9, sim_rev/1e9]})
    fig = px.pie(split, names="Segment", values="Revenue", title="Router vs SIM-only Revenue", color_discrete_sequence=[GLO_GREEN, "#3A4A42"], hole=0.45, labels={"Revenue":"Revenue (₦B)"})
    chart_panel(fig, height=chart_h, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Device Comparison**")
dev_tbl = fc.groupby("device_type").agg(
    Customers=("customer_id","count"),
    Revenue=("total_revenue","sum"),
    Avg_Revenue=("avg_monthly_revenue","mean"),
    Avg_Data_Usage_GB=("avg_data_usage_gb","mean"),
    Network_Complaints=("total_network_complaints","mean"),
    Avg_Signal_Score=("avg_signal_score","mean"),
    Churned=("churn_status", lambda s:(s=="Churned").sum()),
).reset_index()
dev_tbl["Churn Rate"] = dev_tbl["Churned"] / dev_tbl["Customers"]
dev_tbl = dev_tbl.sort_values("Revenue", ascending=False)
show = dev_tbl.copy()
show["Revenue"] = show["Revenue"].map(fmt_naira)
show["Avg_Revenue"] = show["Avg_Revenue"].map(fmt_naira)
show["Churn Rate"] = (show["Churn Rate"]*100).map(lambda x:f"{x:.1f}%")
show["Avg_Data_Usage_GB"] = show["Avg_Data_Usage_GB"].map(lambda x:f"{x:.1f}")
show["Network_Complaints"] = show["Network_Complaints"].map(lambda x:f"{x:.2f}")
show["Avg_Signal_Score"] = show["Avg_Signal_Score"].map(lambda x:f"{x:.3f}")
st.dataframe(show.drop(columns=["Churned"]), use_container_width=True, hide_index=True)

top_rev = dev_tbl.iloc[0]["device_type"] if len(dev_tbl) else "N/A"
top_churn = dev_tbl.sort_values("Churn Rate", ascending=False).iloc[0]["device_type"] if len(dev_tbl) else "N/A"
top_usage = dev_tbl.sort_values("Avg_Data_Usage_GB", ascending=False).iloc[0]["device_type"] if len(dev_tbl) else "N/A"
st.markdown(f"**Highest-revenue device:** {top_rev} | **Highest-churn device:** {top_churn} | **Highest-data-usage device:** {top_usage}")
