from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui import inject_css, executive_header, kpi_strip, chart_panel, section, fmt_naira, fmt_pct, fmt_num, empty_guard, GLO_GREEN, GLO_GREEN_DARK, GLO_GREEN_BRIGHT, GLO_GREEN_SOFT, DANGER, WARN, TEAL, COLOR_SEQ

fc = st.session_state.get("f_customers", pd.DataFrame())
fm = st.session_state.get("f_monthly", pd.DataFrame())
fs = st.session_state.get("f_scored", pd.DataFrame())

if empty_guard(fc):
    st.stop()

total_customers = len(fc)
churned = int((fc["churn_status"] == "Churned").sum())
active = int((fc["churn_status"] == "Active").sum())
churn_rate = churned / total_customers if total_customers else 0
total_revenue = fc["total_revenue"].sum()
revenue_lost = fc.loc[fc["churn_status"] == "Churned", "avg_monthly_revenue"].sum()
active_scored = fs[fs["churn_status"] == "Active"] if len(fs) else fs
revenue_at_risk = active_scored["revenue_at_risk"].sum() if "revenue_at_risk" in active_scored.columns else 0
high_risk = int((active_scored["risk_level"].astype(str) == "High Risk").sum()) if "risk_level" in active_scored.columns else 0

executive_header(
    "Overview of <em>customer intelligence</em>",
    "Who the customers are, how revenue is performing, where churn happens, and which accounts need attention.",
    pills=[
        f"<b>{fmt_num(total_customers)}</b> customers in scope",
        f"<b>{fmt_pct(churn_rate)}</b> churn rate",
        f"<b>{fmt_naira(revenue_at_risk)}</b> revenue at risk",
        f"<b>{fmt_num(high_risk)}</b> high-risk accounts",
    ],
    icon="monitoring",
)

kpi_strip([
    {"label": "Total Customers", "value": fmt_num(total_customers), "delta": "Current filter scope", "accent": GLO_GREEN_DARK},
    {"label": "Churned Customers", "value": fmt_num(churned), "delta": f"{fmt_pct(churn_rate)} churn rate", "accent": TEAL},
    {"label": "Total Revenue", "value": fmt_naira(total_revenue), "delta": "Revenue in scope", "accent": "#16A34A"},
    {"label": "Revenue Lost", "value": fmt_naira(revenue_lost), "delta": "Churned monthly revenue", "accent": DANGER},
    {"label": "Revenue at Risk", "value": fmt_naira(revenue_at_risk), "delta": "Monthly rev × probability", "accent": WARN},
    {"label": "High-Risk Customers", "value": fmt_num(high_risk), "delta": "Probability ≥ 60%", "accent": "#FF8A5C"},
])

chart_cfg = {"displayModeBar": False, "responsive": True}
chart_h = 300

st.markdown("<div style='height:0.05rem'></div>", unsafe_allow_html=True)

# Row 1 — trends
r1c1, r1c2 = st.columns(2, gap="small")
with r1c1:
    rev_trend = fm.groupby(["month_index", "month"], as_index=False)["monthly_revenue"].sum().sort_values("month_index")
    rev_trend["rev_b"] = rev_trend["monthly_revenue"] / 1e9
    fig = px.line(rev_trend, x="month", y="rev_b", markers=True, title="Monthly Revenue", labels={"rev_b": "Revenue (₦B)"})
    fig.update_traces(line_color=GLO_GREEN, marker=dict(color=GLO_GREEN_BRIGHT, size=5), line_width=2.5)
    fig.update_yaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    fig.update_xaxes(tickangle=-30, tickvals=rev_trend["month"][::3])
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r1c2:
    status_trend = fm.groupby(["month_index", "month", "churn_status"]).size().reset_index(name="customers")
    fig = px.bar(
        status_trend, x="month", y="customers", color="churn_status", barmode="group",
        title="Active vs Churned by Month",
        color_discrete_map={"Active": GLO_GREEN, "Churned": DANGER}
    )
    fig.update_xaxes(tickangle=-30, tickvals=status_trend["month"].drop_duplicates()[::3])
    fig.update_traces(marker_line_width=1, marker_line_color="#FFFFFF")
    chart_panel(fig, height=chart_h, config=chart_cfg)
r2c1, r2c2 = st.columns(2, gap="small")
with r2c1:
    churn_trend = fm.groupby(["month_index", "month"]).agg(total=("customer_id", "count"), churned=("churn_status", lambda s: (s == "Churned").sum())).reset_index()
    churn_trend["churn_rate"] = churn_trend["churned"] / churn_trend["total"]
    fig = px.line(churn_trend, x="month", y="churn_rate", markers=True, title="Monthly Churn Rate")
    fig.update_traces(line_color=WARN, marker=dict(color=GLO_GREEN_BRIGHT, size=5), line_width=2.5)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickangle=-30, tickvals=churn_trend["month"][::3])
    chart_panel(fig, height=chart_h, config=chart_cfg)

with r2c2:
    reasons = fc[fc["churn_status"] == "Churned"].groupby("churn_reason").size().reset_index(name="customers").sort_values("customers", ascending=False)
    reasons = reasons[reasons["churn_reason"] != "Active"].head(5).sort_values("customers", ascending=True)
    fig = px.bar(
        reasons, x="customers", y="churn_reason", orientation="h", title="Top Churn Reasons",
        color="customers", color_continuous_scale=[GLO_GREEN_SOFT, "#0E9F6E", GLO_GREEN]
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(marker_line_width=1, marker_line_color="#FFFFFF")
    chart_panel(fig, height=chart_h, config=chart_cfg)
r3c1, r3c2 = st.columns(2, gap="small")
with r3c1:
    rev_dev = fc.groupby("device_type", as_index=False)["total_revenue"].sum().sort_values("total_revenue", ascending=False)
    rev_dev["rev_b"] = rev_dev["total_revenue"] / 1e9
    fig = px.bar(
        rev_dev, x="device_type", y="rev_b", title="Revenue by Device",
        labels={"rev_b": "Revenue (₦B)"}
    )
    fig.update_traces(marker_color=GLO_GREEN, marker_line_width=1, marker_line_color="#FFFFFF")
    fig.update_yaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r3c2:
    churn_state = fc.groupby("state").agg(customers=("customer_id", "count"), churned=("churn_status", lambda s: (s == "Churned").sum())).reset_index()
    churn_state["churn_rate"] = churn_state["churned"] / churn_state["customers"]
    churn_state = churn_state.sort_values("churn_rate", ascending=False).head(5).sort_values("churn_rate", ascending=True)
    fig = px.bar(
        churn_state, x="churn_rate", y="state", orientation="h", title="Top 5 States by Churn Rate",
        color="churn_rate", color_continuous_scale=[GLO_GREEN_SOFT, "#0E9F6E", GLO_GREEN]
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(marker_line_width=1, marker_line_color="#FFFFFF")
    chart_panel(fig, height=chart_h, config=chart_cfg)
