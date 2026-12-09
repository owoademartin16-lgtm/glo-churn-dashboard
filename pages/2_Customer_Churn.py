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

total = len(fc)
churned = fc[fc["churn_status"] == "Churned"]
active = fc[fc["churn_status"] == "Active"]
churn_rate = len(churned) / total if total else 0
revenue_lost = churned["avg_monthly_revenue"].sum()
active_scored = fs[fs["churn_status"] == "Active"] if len(fs) else fs
revenue_at_risk = active_scored["revenue_at_risk"].sum() if "revenue_at_risk" in active_scored.columns else 0

executive_header(
    "Customer <em>Churn</em>",
    "Churn concentration across time, geography, device, and subscription, plus the revenue already lost and still exposed.",
    pills=[
        f"<b>{fmt_num(len(churned))}</b> churned customers",
        f"<b>{fmt_naira(revenue_lost)}</b> monthly revenue lost",
        f"<b>{fmt_naira(revenue_at_risk)}</b> revenue at risk",
    ],
    eyebrow="GLO NIGERIA · CHURN INTELLIGENCE",
    icon="person_off",
)

kpi_strip([
    {"label": "Total Customers", "value": fmt_num(total), "delta": "Current filter scope", "accent": GLO_GREEN},
    {"label": "Active Customers", "value": fmt_num(len(active)), "delta": f"{fmt_pct(len(active)/total if total else 0)} of base", "accent": TEAL},
    {"label": "Churned Customers", "value": fmt_num(len(churned)), "delta": f"{fmt_pct(churn_rate)} churn rate", "accent": DANGER},
    {"label": "Monthly Churned Revenue", "value": fmt_naira(revenue_lost), "delta": "Avg monthly rev of churned", "accent": ORANGE},
    {"label": "Revenue at Risk", "value": fmt_naira(revenue_at_risk), "delta": "Predicted monthly exposure", "accent": "#FF8A5C"},
])

chart_cfg = {"displayModeBar": False, "responsive": True}
chart_h = 300

st.markdown("<div style='height:0.2rem'></div>", unsafe_allow_html=True)

# Row 1 — trends & drivers
r1c1, r1c2 = st.columns(2, gap="small")
with r1c1:
    trend = fm.groupby(["month_index","month","churn_status"]).size().reset_index(name="customers")
    fig = px.bar(trend, x="month", y="customers", color="churn_status", barmode="group",
                 title="Active vs Churned by Month",
                 color_discrete_map={"Active":GLO_GREEN,"Churned":DANGER})
    fig.update_xaxes(tickangle=-30, tickvals=trend["month"].drop_duplicates()[::3])
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r1c2:
    rate = fm.groupby(["month_index","month"]).agg(total_m=("customer_id","count"), churned_m=("churn_status",lambda s:(s=="Churned").sum())).reset_index()
    rate["churn_rate"] = rate["churned_m"] / rate["total_m"]
    fig = px.line(rate, x="month", y="churn_rate", markers=True, title="Monthly Churn Rate")
    fig.update_traces(line_color=WARN, marker=dict(color=GLO_GREEN, size=5), line_width=2.5)
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickangle=-30, tickvals=rate["month"][::3])
    chart_panel(fig, height=chart_h, config=chart_cfg)
r2c1, r2c2 = st.columns(2, gap="small")
with r2c1:
    reason_tbl = churned[churned["churn_reason"]!="Active"].groupby("churn_reason").agg(
        customers=("customer_id","count"), revenue_lost=("avg_monthly_revenue","sum")).reset_index()
    reason_tbl["pct"] = reason_tbl["customers"] / reason_tbl["customers"].sum() if len(reason_tbl) else 0
    reason_tbl = reason_tbl.sort_values("customers", ascending=False).head(5).sort_values("customers", ascending=True)
    fig = px.bar(reason_tbl, x="customers", y="churn_reason", orientation="h", title="Top 5 Churn Reasons",
                 hover_data={"pct":":.1%"}, color_discrete_sequence=[DANGER])
    chart_panel(fig, height=chart_h, config=chart_cfg)

with r2c2:
    st_tbl = fc.groupby("state").agg(total_s=("customer_id","count"), churned_s=("churn_status",lambda s:(s=="Churned").sum()),
                                     revenue_lost=("avg_monthly_revenue", lambda s: s[fc.loc[s.index,"churn_status"]=="Churned"].sum())).reset_index()
    st_tbl["churn_rate"] = st_tbl["churned_s"] / st_tbl["total_s"]
    st_tbl = st_tbl.nlargest(5, "churn_rate").sort_values("churn_rate", ascending=True)
    fig = px.bar(st_tbl, x="churn_rate", y="state", orientation="h", title="Top 5 States by Churn Rate",
                 color_discrete_sequence=[WARN])
    fig.update_xaxes(tickformat=".0%")
    chart_panel(fig, height=chart_h, config=chart_cfg)
r3c1, r3c2 = st.columns(2, gap="small")
with r3c1:
    dev = fc.groupby("device_type").agg(total_d=("customer_id","count"), churned_d=("churn_status",lambda s:(s=="Churned").sum())).reset_index()
    dev["churn_rate"] = dev["churned_d"]/dev["total_d"]
    fig = px.bar(dev.sort_values("churn_rate"), x="device_type", y="churn_rate", title="Churn by Device",
                 color="device_type", color_discrete_sequence=COLOR_SEQ)
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(showlegend=False)
    chart_panel(fig, height=chart_h, config=chart_cfg)
with r3c2:
    sub = fc.groupby("subscription_type").agg(total_sub=("customer_id","count"), churned_sub=("churn_status",lambda s:(s=="Churned").sum())).reset_index()
    sub["churn_rate"] = sub["churned_sub"]/sub["total_sub"]
    fig = px.bar(sub.sort_values("churn_rate", ascending=True), x="churn_rate", y="subscription_type", orientation="h",
                 title="Churn by Subscription", color_discrete_sequence=[GLO_GREEN])
    fig.update_xaxes(tickformat=".0%")
    chart_panel(fig, height=chart_h, config=chart_cfg)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Churn Reason Detail**")
reason_tbl2 = churned[churned["churn_reason"]!="Active"].groupby("churn_reason").agg(
    customers=("customer_id","count"),
    revenue_lost=("avg_monthly_revenue","sum")
).reset_index()
if not reason_tbl2.empty:
    reason_tbl2["pct"] = reason_tbl2["customers"] / reason_tbl2["customers"].sum()
    reason_tbl2 = reason_tbl2.sort_values("customers", ascending=False)
    reason_tbl2["Revenue Lost"] = reason_tbl2["revenue_lost"].map(fmt_naira)
    reason_tbl2["Percent"] = (reason_tbl2["pct"]*100).map(lambda x: f"{x:.1f}%")
    st.dataframe(reason_tbl2[["churn_reason","customers","Percent","Revenue Lost"]].rename(columns={"churn_reason":"Churn Reason","customers":"Customers"}), use_container_width=True, hide_index=True)

st.markdown("**State-Level Churn Summary**")
state_summary = fc.groupby("state").agg(
    Total_Customers=("customer_id","count"),
    Active_Customers=("churn_status", lambda s:(s=="Active").sum()),
    Churned_Customers=("churn_status", lambda s:(s=="Churned").sum()),
    Revenue=("total_revenue","sum"),
    Revenue_Lost=("avg_monthly_revenue", lambda s: s[fc.loc[s.index,"churn_status"]=="Churned"].sum()),
    Avg_Signal_Score=("avg_signal_score","mean"),
    Avg_Congestion=("avg_congestion_score","mean"),
).reset_index()
state_summary["Churn Rate"] = state_summary["Churned_Customers"] / state_summary["Total_Customers"]
if len(fs):
    rar = fs.groupby("state")["revenue_at_risk"].sum()
    state_summary["Revenue at Risk"] = state_summary["state"].map(rar).fillna(0)
else:
    state_summary["Revenue at Risk"] = 0
state_summary = state_summary.sort_values("Churn Rate", ascending=False)
display = state_summary.copy()
for col in ["Revenue","Revenue_Lost","Revenue at Risk"]:
    display[col] = display[col].map(fmt_naira)
display["Churn Rate"] = (display["Churn Rate"]*100).map(lambda x:f"{x:.1f}%")
display["Avg_Signal_Score"] = display["Avg_Signal_Score"].map(lambda x:f"{x:.2f}")
display["Avg_Congestion"] = display["Avg_Congestion"].map(lambda x:f"{x:.2f}")
st.dataframe(display.rename(columns={"state":"State","Avg_Signal_Score":"Avg Signal Score","Avg_Congestion":"Avg Congestion"}), use_container_width=True, hide_index=True)

# Dynamic callouts
if not state_summary.empty:
    worst = state_summary.iloc[0]
    best = state_summary.sort_values("Churn Rate", ascending=True).iloc[0]
    st.markdown(f"**Highest churn rate:** {worst['state']} ({worst['Churn Rate']*100:.1f}%).  ")
    st.markdown(f"**Lowest churn rate:** {best['state']} ({best['Churn Rate']*100:.1f}%).")
