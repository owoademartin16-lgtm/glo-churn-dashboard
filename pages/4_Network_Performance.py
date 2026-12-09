from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui import inject_css, executive_header, kpi_strip, chart_panel, style_fig, fmt_naira, fmt_pct, fmt_num, empty_guard, GLO_GREEN, DANGER, WARN, TEAL, VIOLET, ORANGE, COLOR_SEQ

fc = st.session_state.get("f_customers", pd.DataFrame())
fn = st.session_state.get("f_network", pd.DataFrame())
fm = st.session_state.get("f_monthly", pd.DataFrame())
if empty_guard(fn):
    st.stop()

avg_down = fn["download_speed_mbps"].mean() if len(fn) else 0
avg_up = fn["upload_speed_mbps"].mean() if len(fn) else 0
avg_lat = fn["latency_ms"].mean() if len(fn) else 0
avg_util = fn["network_utilization_pct"].mean() if len(fn) else 0
avg_downtime = fn["network_downtime_minutes"].mean() / 60 if len(fn) else 0
poor_signal_rate = (fn["signal_score"] > 0.6).mean() if len(fn) else 0
complaint_rate = (fn["network_complaints"] > 0).mean() if len(fn) else 0

executive_header(
    "Network <em>Performance</em>",
    "Signal quality, congestion, speed, downtime, and complaint patterns across time and locations.",
    pills=[
        f"<b>{avg_down:.1f} Mbps</b> avg download",
        f"<b>{avg_lat:.0f} ms</b> avg latency",
        f"<b>{avg_util:.1f}%</b> utilization",
        f"<b>{fmt_pct(complaint_rate)}</b> complaint rate",
    ],
    eyebrow="GLO NIGERIA · NETWORK INTELLIGENCE",
    icon="cell_tower",
)

kpi_strip([
    {"label": "Avg Download Speed", "value": f"{avg_down:.1f} Mbps", "delta": "Across filtered network data", "accent": GLO_GREEN},
    {"label": "Avg Latency", "value": f"{avg_lat:.0f} ms", "delta": "Round-trip delay", "accent": "#7AA2FF"},
    {"label": "Network Utilization", "value": f"{avg_util:.1f}%", "delta": "Average load", "accent": WARN},
    {"label": "Poor Signal Rate", "value": fmt_pct(poor_signal_rate), "delta": "Signal score > 0.6", "accent": DANGER},
    {"label": "Complaint Rate", "value": fmt_pct(complaint_rate), "delta": "Observations with complaints", "accent": VIOLET},
])

chart_cfg = {"displayModeBar": False, "responsive": True}

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c1,c2 = st.columns(2, gap="small")
with c1:
    by_hour = fn.groupby("hour", as_index=False).agg(util=("network_utilization_pct","mean"), speed=("download_speed_mbps","mean"), complaints=("network_complaints","mean"))
    by_hour["poor_signal_rate"] = fn.assign(poor=fn["signal_score"]>0.6).groupby("hour")["poor"].mean().values
    fig = px.line(by_hour, x="hour", y="util", markers=True, title="Network Utilization by Hour")
    fig.update_traces(line_color=WARN, marker=dict(color=WARN, size=5), line_width=2.5)
    fig.update_yaxes(title="Utilization %")
    chart_panel(fig, height=300, config=chart_cfg)
with c2:
    fig = px.line(by_hour, x="hour", y="speed", markers=True, title="Download Speed by Hour")
    fig.update_traces(line_color=GLO_GREEN, marker=dict(color=GLO_GREEN, size=5), line_width=2.5)
    fig.update_yaxes(title="Mbps")
    chart_panel(fig, height=300, config=chart_cfg)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c3,c4 = st.columns(2, gap="small")
with c3:
    fig = px.bar(by_hour, x="hour", y="poor_signal_rate", title="Poor Signal Rate by Hour")
    fig.update_traces(marker_color=DANGER)
    fig.update_yaxes(tickformat=".0%")
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")
with c4:
    fig = px.bar(by_hour, x="hour", y="complaints", title="Average Network Complaints by Hour")
    fig.update_traces(marker_color=VIOLET)
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c5,c6 = st.columns(2, gap="small")
with c5:
    by_dow = fn.groupby("day_of_week", as_index=False).agg(
        speed=("download_speed_mbps","mean"), util=("network_utilization_pct","mean"),
        complaints=("network_complaints","mean"))
    by_dow["poor_signal_rate"] = fn.assign(poor=fn["signal_score"]>0.6).groupby("day_of_week")["poor"].mean().values
    order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    by_dow["day_of_week"] = pd.Categorical(by_dow["day_of_week"], categories=order, ordered=True)
    by_dow = by_dow.sort_values("day_of_week")
    fig = px.bar(by_dow, x="day_of_week", y="util", title="Network Utilization by Day of Week", color_discrete_sequence=[WARN])
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")
with c6:
    fig = px.line(by_dow, x="day_of_week", y="speed", markers=True, title="Download Speed by Day of Week", color_discrete_sequence=[GLO_GREEN])
    fig.update_traces(line_color=GLO_GREEN, marker=dict(color=GLO_GREEN, size=6), line_width=2.5)
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
metric = st.selectbox("Heatmap Metric", ["Network Congestion (Utilization %)", "Poor Signal Rate", "Network Complaints"], key="heat_metric")
heat_df = fn.copy()
heat_df["poor_signal"] = (heat_df["signal_score"] > 0.6).astype(int)
if metric == "Network Congestion (Utilization %)":
    pivot = heat_df.pivot_table(index="day_of_week", columns="hour", values="network_utilization_pct", aggfunc="mean")
    color_scale = "YlOrRd"
elif metric == "Poor Signal Rate":
    pivot = heat_df.pivot_table(index="day_of_week", columns="hour", values="poor_signal", aggfunc="mean")
    color_scale = "Reds"
else:
    pivot = heat_df.pivot_table(index="day_of_week", columns="hour", values="network_complaints", aggfunc="mean")
    color_scale = "Purples"
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
pivot = pivot.reindex(order)
fig = px.imshow(pivot, aspect="auto", color_continuous_scale=color_scale, title=f"Day of Week × Hour — {metric}")
chart_panel(fig, height=310, config=chart_cfg)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c1,c2,c3 = st.columns(3)
with c1:
    tl_state = st.selectbox("State", ["All States"] + sorted(fn["state"].unique().tolist()), key="tl_state")
with c2:
    tl_device = st.selectbox("Device Type", ["All Devices"] + sorted(fn["device_type"].unique().tolist()), key="tl_device")
with c3:
    tl_month = st.selectbox("Month", ["All Months"] + sorted(fn["month"].dropna().unique().tolist()), key="tl_month")
tlf = fn.copy()
if tl_state != "All States": tlf = tlf[tlf["state"] == tl_state]
if tl_device != "All Devices": tlf = tlf[tlf["device_type"] == tl_device]
if tl_month != "All Months": tlf = tlf[tlf["month"] == tl_month]
if len(tlf):
    tl = tlf.groupby("hour", as_index=False).agg(
        utilization=("network_utilization_pct","mean"),
        download=("download_speed_mbps","mean"),
        complaints=("network_complaints","mean"),
        poor_signal_rate=("signal_score", lambda s:(s>0.6).mean()),
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tl["hour"], y=tl["utilization"], name="Utilization %", line=dict(color=WARN)))
    fig.add_trace(go.Scatter(x=tl["hour"], y=tl["download"], name="Download Mbps", line=dict(color=GLO_GREEN)))
    fig.add_trace(go.Scatter(x=tl["hour"], y=tl["complaints"]*20, name="Complaints (scaled)", line=dict(color=VIOLET, dash="dot")))
    fig.add_trace(go.Scatter(x=tl["hour"], y=tl["poor_signal_rate"]*100, name="Poor Signal %", line=dict(color=DANGER, dash="dash")))
    fig.update_layout(title="Network Problem Timeline by Hour")
    chart_panel(fig, height=310, config=chart_cfg, legend="bottom")
    worst_hr = int(tl.sort_values(["utilization","complaints"], ascending=False).iloc[0]["hour"])
    st.html(f'<div class="tx-note">Most stressed hour in this selection: <b>{worst_hr:02d}:00</b>. High utilization and complaints often coincide with lower speeds and higher poor-signal exposure.</div>')
else:
    st.info("No network data for the selected timeline filters.")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
if not empty_guard(fc):
    churned = fc[fc["churn_status"]=="Churned"]
    fc2 = fc.copy()
    fc2["Poor Signal"] = fc2["avg_signal_score"] > 0.6
    fc2["High Congestion"] = fc2["avg_congestion_score"] > 0.6
    fc2["Slow Internet"] = fc2["avg_download_speed_mbps"] < 10
    fc2["High Downtime"] = fc2["avg_downtime_hours"] > 4
    fc2["High Dropped Calls"] = fc2["avg_dropped_call_rate"] > 4
    rows = []
    for col in ["Poor Signal","High Congestion","Slow Internet","High Downtime","High Dropped Calls"]:
        g = fc2.groupby(col)["churn_status"].apply(lambda s:(s=="Churned").mean())
        rows.append({"Condition": col, "With Condition": g.get(True,0), "Without Condition": g.get(False,0)})
    comp = pd.DataFrame(rows)
    fig = px.bar(comp.melt(id_vars="Condition", var_name="Group", value_name="Churn Rate"), x="Condition", y="Churn Rate", color="Group", barmode="group",
                 title="Churn Rate by Network Condition",
                 color_discrete_map={"With Condition":DANGER,"Without Condition":GLO_GREEN})
    fig.update_yaxes(tickformat=".0%")
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    net_reason_set = {"Poor signal coverage","Network congestion","Slow internet speed","Frequent network downtime"}
    rank_rows = []
    for r in ["Poor signal coverage","Network congestion","Slow internet speed","Frequent network downtime"]:
        ccount = int((churned["churn_reason"]==r).sum())
        rev = churned.loc[churned["churn_reason"]==r, "avg_monthly_revenue"].sum()
        rank_rows.append({"Issue":r, "Churned Customers":ccount, "Revenue Lost":rev})
    drop_proxy = churned[churned["avg_dropped_call_rate"] > 5]
    rank_rows.append({"Issue":"Dropped calls (high dropped-call churners)", "Churned Customers":len(drop_proxy), "Revenue Lost":drop_proxy["avg_monthly_revenue"].sum()})
    rank = pd.DataFrame(rank_rows).sort_values(["Churned Customers","Revenue Lost"], ascending=False)
    rank["Revenue Lost"] = rank["Revenue Lost"].map(fmt_naira)
    st.markdown("**Network-Related Churn Ranking**")
    st.dataframe(rank.reset_index(drop=True), use_container_width=True, hide_index=True)

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
    st.markdown("**Network-Related Churn by State**")
    nrc = churned[churned["churn_reason"].isin(net_reason_set)]
    nrs = nrc.groupby("state").agg(network_churned=("customer_id","count"), revenue_lost=("avg_monthly_revenue","sum")).reset_index().sort_values("network_churned", ascending=False)
    nrs["revenue_lost"] = nrs["revenue_lost"].map(fmt_naira)
    st.dataframe(nrs, use_container_width=True, hide_index=True)
