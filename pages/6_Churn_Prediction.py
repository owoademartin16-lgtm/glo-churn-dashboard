from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui import inject_css, executive_header, kpi_strip, chart_panel, style_fig, fmt_naira, fmt_pct, fmt_num, empty_guard, GLO_GREEN, DANGER, WARN, TEAL, VIOLET, COLOR_SEQ
from src.model import get_feature_importance

fs = st.session_state.get("f_scored", pd.DataFrame())
fc = st.session_state.get("f_customers", pd.DataFrame())
model_bundle = st.session_state.get("model_bundle", {})
feat_imp = st.session_state.get("feat_imp", pd.DataFrame())

if empty_guard(fs):
    st.stop()

active = fs[fs["churn_status"] == "Active"].copy()
high = active[active["risk_level"].astype(str) == "High Risk"]
med = active[active["risk_level"].astype(str) == "Medium Risk"]
low = active[active["risk_level"].astype(str) == "Low Risk"]
rev_at_risk = active["revenue_at_risk"].sum()
avg_prob = active["churn_probability"].mean() if len(active) else 0

executive_header(
    "Churn <em>Prediction</em>",
    "Machine learning churn risk scoring, model performance, drivers, and revenue-at-risk prioritization.",
    pills=[
        f"<b>{fmt_num(len(active))}</b> active customers scored",
        f"<b>{fmt_num(len(high))}</b> high-risk accounts",
        f"<b>{fmt_naira(rev_at_risk)}</b> revenue at risk",
        f"<b>{fmt_pct(avg_prob)}</b> avg churn probability",
    ],
    eyebrow="GLO NIGERIA · PREDICTIVE INTELLIGENCE",
    icon="model_training",
)

kpi_strip([
    {"label": "Total Active Customers", "value": fmt_num(len(active)), "delta": "Scored by final model", "accent": GLO_GREEN},
    {"label": "High-Risk Customers", "value": fmt_num(len(high)), "delta": fmt_pct(len(high)/len(active) if len(active) else 0), "accent": DANGER},
    {"label": "Medium-Risk Customers", "value": fmt_num(len(med)), "delta": fmt_pct(len(med)/len(active) if len(active) else 0), "accent": WARN},
    {"label": "Low-Risk Customers", "value": fmt_num(len(low)), "delta": fmt_pct(len(low)/len(active) if len(active) else 0), "accent": TEAL},
    {"label": "Revenue at Risk", "value": fmt_naira(rev_at_risk), "delta": "Monthly revenue × churn probability", "accent": "#FF8A5C"},
])

chart_cfg = {"displayModeBar": False, "responsive": True}

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Model Performance**")
results = model_bundle.get("results", {})
if results:
    perf_rows = []
    for name, m in results.items():
        perf_rows.append({"Model": name, **{k: m[k] for k in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]}})
    perf = pd.DataFrame(perf_rows)
    perf_display = perf.copy()
    for col in ["Accuracy","Precision","Recall","F1-score","ROC-AUC"]:
        perf_display[col] = (perf_display[col]*100).map(lambda x:f"{x:.2f}%")
    st.dataframe(perf_display, use_container_width=True, hide_index=True)

    c1,c2 = st.columns(2, gap="small")
    with c1:
        fig = px.bar(perf.melt(id_vars="Model", var_name="Metric", value_name="Score"), x="Model", y="Score", color="Metric", barmode="group",
                     title="Model Comparison", color_discrete_sequence=COLOR_SEQ)
        fig.update_yaxes(tickformat=".0%", range=[0,1])
        chart_panel(fig, height=330, config=chart_cfg, legend="bottom")
    with c2:
        fig = go.Figure()
        for name, m in results.items():
            fig.add_trace(go.Scatter(x=m["fpr"], y=m["tpr"], mode="lines", name=f"{name} (AUC={m['ROC-AUC']:.3f})"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random", line=dict(dash="dash", color="#5A6B60")))
        fig.update_layout(title="ROC Curves")
        style_fig(fig, height=330, legend="bottom")
        fig.update_xaxes(title_text="False Positive Rate")
        fig.update_yaxes(title_text="True Positive Rate")
        with st.container(border=True):
            st.plotly_chart(fig, width="stretch", config=chart_cfg, theme=None)

    final_name = model_bundle.get("final_name", "N/A")
    st.success(f"**Selected final model:** {final_name}. Selection prioritizes churn-class recall, then ROC-AUC and F1, to reduce missed at-risk customers.")

    cm = np.array(results.get(final_name, {}).get("confusion_matrix", [[0,0],[0,0]]))
    cm_df = pd.DataFrame(cm, index=["Actual Active","Actual Churned"], columns=["Predicted Active","Predicted Churned"])
    fig = px.imshow(cm_df, text_auto=True, color_continuous_scale="Greens", title=f"Confusion Matrix — {final_name}")
    style_fig(fig, height=300)
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch", config=chart_cfg, theme=None)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Feature Importance**")
if len(feat_imp):
    top5 = feat_imp.head(5).sort_values("importance", ascending=True)
    fig = px.bar(top5, x="importance", y="base_feature", orientation="h", title="Top 5 Churn Drivers", color_discrete_sequence=[GLO_GREEN])
    fig.update_layout(xaxis_title="Importance", yaxis_title="Feature")
    chart_panel(fig, height=330, config=chart_cfg)
    feat_display = feat_imp.head(15).rename(columns={"base_feature":"Feature","importance":"Importance","importance_pct":"Importance %"})
    st.dataframe(feat_display, use_container_width=True, hide_index=True)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
if len(active):
    risk_dist = active["risk_level"].astype(str).value_counts().reindex(["Low Risk","Medium Risk","High Risk"]).fillna(0).reset_index()
    risk_dist.columns = ["Risk Level","Customers"]
    fig = px.bar(risk_dist, x="Risk Level", y="Customers", color="Risk Level",
                 color_discrete_map={"Low Risk":GLO_GREEN,"Medium Risk":WARN,"High Risk":DANGER},
                 title="Active Customers by Risk Level")
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**High-Risk Customer Table**")
table_cols = ["customer_id","state","device_type","subscription_type","avg_monthly_revenue","avg_signal_score","total_network_complaints","churn_probability","risk_level","revenue_at_risk"]
tbl = active[table_cols].copy()
tbl = tbl.rename(columns={
    "customer_id":"Customer","state":"State","device_type":"Device","subscription_type":"Subscription",
    "avg_monthly_revenue":"Revenue","avg_signal_score":"Signal Score","total_network_complaints":"Complaints",
    "churn_probability":"Churn Probability","risk_level":"Risk","revenue_at_risk":"Revenue at Risk"
})

tc1, tc2, tc3, tc4 = st.columns(4)
with tc1:
    t_state = st.selectbox("Table State", ["All States"] + sorted(tbl["State"].unique().tolist()), key="t_state")
with tc2:
    t_dev = st.selectbox("Table Device", ["All Devices"] + sorted(tbl["Device"].unique().tolist()), key="t_dev")
with tc3:
    t_sub = st.selectbox("Table Subscription", ["All Subscriptions"] + sorted(tbl["Subscription"].unique().tolist()), key="t_sub")
with tc4:
    t_risk = st.selectbox("Table Risk", ["All Risk Levels","Low Risk","Medium Risk","High Risk"], key="t_risk")

tf = tbl.copy()
if t_state != "All States": tf = tf[tf["State"]==t_state]
if t_dev != "All Devices": tf = tf[tf["Device"]==t_dev]
if t_sub != "All Subscriptions": tf = tf[tf["Subscription"]==t_sub]
if t_risk != "All Risk Levels": tf = tf[tf["Risk"].astype(str)==t_risk]

sort_by = st.selectbox("Sort by", ["Churn Probability","Revenue at Risk","Revenue"], index=0, key="t_sort")
tf = tf.sort_values(sort_by, ascending=False)

show = tf.copy()
show["Revenue"] = show["Revenue"].map(fmt_naira)
show["Revenue at Risk"] = show["Revenue at Risk"].map(fmt_naira)
show["Churn Probability"] = (show["Churn Probability"]*100).map(lambda x:f"{x:.1f}%")
show["Signal Score"] = show["Signal Score"].map(lambda x:f"{x:.3f}")
st.dataframe(show.head(300), use_container_width=True, hide_index=True)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Explain Why Customers Are At Risk**")
hr = active[active["risk_level"].astype(str)=="High Risk"].sort_values("churn_probability", ascending=False)
if len(hr) == 0:
    st.info("No high-risk customers in the current filter scope.")
else:
    selected_id = st.selectbox("Select high-risk customer", hr["customer_id"].head(200).tolist(), key="risk_customer")
    row = hr[hr["customer_id"] == selected_id].iloc[0]

    reasons = []
    if row["avg_signal_score"] > 0.6: reasons.append(f"Poor signal exposure (avg signal score {row['avg_signal_score']:.2f})")
    if row["avg_congestion_score"] > 0.6: reasons.append(f"High congestion exposure (avg congestion score {row['avg_congestion_score']:.2f})")
    if row["avg_download_speed_mbps"] < 10: reasons.append(f"Slow download speed ({row['avg_download_speed_mbps']:.1f} Mbps)")
    if row["avg_downtime_hours"] > 3: reasons.append(f"Frequent downtime ({row['avg_downtime_hours']:.1f} hrs avg/month)")
    if row["total_network_complaints"] > 5: reasons.append(f"High network complaints ({int(row['total_network_complaints'])} total)")
    if row["total_service_complaints"] > 2: reasons.append(f"Customer service complaints ({int(row['total_service_complaints'])} total)")
    if row["avg_dropped_call_rate"] > 4: reasons.append(f"High dropped call rate ({row['avg_dropped_call_rate']:.2f}%)")
    if row["avg_latency_ms"] > 120: reasons.append(f"High latency ({row['avg_latency_ms']:.0f} ms)")
    if row["monthly_usage_trend"] < -0.5: reasons.append(f"Declining usage trend ({row['monthly_usage_trend']:.2f} GB/month slope)")
    if row["avg_monthly_revenue"] > 25000: reasons.append(f"High-value account at risk ({fmt_naira(row['avg_monthly_revenue'])}/month)")
    if not reasons:
        reasons.append("Risk is driven by a combination of moderate network, usage, and account signals.")

    st.markdown(f"""
    <div class='insight-box'>
    <strong>Customer {selected_id}</strong><br/>
    <span style='color:#DC2626;font-weight:700;'>High Risk</span> &nbsp;|&nbsp;
    Churn Probability: <strong>{row['churn_probability']*100:.1f}%</strong> &nbsp;|&nbsp;
    Revenue at Risk: <strong>{fmt_naira(row['revenue_at_risk'])}</strong><br/><br/>
    <strong>Potential risk factors:</strong>
    <ul>{"".join(f"<li>{r}</li>" for r in reasons[:6])}</ul>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Customer feature snapshot"):
        snap_cols = ["state","device_type","subscription_type","avg_monthly_revenue","avg_data_usage_gb","avg_signal_score","avg_congestion_score","avg_download_speed_mbps","avg_latency_ms","avg_downtime_hours","avg_dropped_call_rate","total_network_complaints","total_service_complaints","poor_signal_months","peak_congestion_months","monthly_usage_trend"]
        snap = row[snap_cols].to_frame("Value")
        snap["Value"] = snap["Value"].map(str)
        st.dataframe(snap, width="stretch")
