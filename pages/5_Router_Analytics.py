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
if empty_guard(fc):
    st.stop()

routers = fc[fc["router_count"] > 0].copy()
if empty_guard(routers, "No router customers in the selected filters."):
    st.stop()

total_router = len(routers)
router_rev = routers["total_revenue"].sum()
router_churn = (routers["churn_status"]=="Churned").mean() if len(routers) else 0
avg_rev = routers["avg_monthly_revenue"].mean() if len(routers) else 0
avg_usage = routers["avg_data_usage_gb"].mean() if len(routers) else 0

sub_pop = routers.groupby("router_subscription").agg(customers=("customer_id","count"), revenue=("total_revenue","sum"), churned=("churn_status", lambda s:(s=="Churned").sum())).reset_index()
sub_pop["churn_rate"] = sub_pop["churned"]/sub_pop["customers"]
sub_pop["rev_b"] = sub_pop["revenue"] / 1e9
most_popular = sub_pop.sort_values("customers", ascending=False).iloc[0]["router_subscription"] if len(sub_pop) else "N/A"

executive_header(
    "Router <em>Analytics</em>",
    "Performance of router and MiFi customers: subscription popularity, revenue, usage, and churn.",
    pills=[
        f"<b>{fmt_num(total_router)}</b> router customers",
        f"<b>{fmt_naira(router_rev)}</b> router revenue",
        f"<b>{fmt_pct(router_churn)}</b> router churn rate",
        f"<b>{most_popular}</b> top subscription",
    ],
    eyebrow="GLO NIGERIA · ROUTER INTELLIGENCE",
    icon="router",
)

kpi_strip([
    {"label": "Total Router Customers", "value": fmt_num(total_router), "delta": "router_count > 0", "accent": GLO_GREEN},
    {"label": "Router Revenue", "value": fmt_naira(router_rev), "delta": "12-month total", "accent": TEAL},
    {"label": "Router Churn Rate", "value": fmt_pct(router_churn), "delta": "Churned / router base", "accent": DANGER},
    {"label": "Avg Router Data Usage", "value": f"{avg_usage:.1f} GB", "delta": "Monthly average", "accent": ORANGE},
    {"label": "Most Popular Subscription", "value": most_popular, "delta": "By customer count", "accent": WARN},
])

chart_cfg = {"displayModeBar": False, "responsive": True}

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c1, c2 = st.columns(2, gap="small")
with c1:
    fig = px.bar(sub_pop.sort_values("customers"), x="customers", y="router_subscription", orientation="h",
                 title="Router Customers by Subscription", color="router_subscription", color_discrete_sequence=COLOR_SEQ)
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")
with c2:
    fig = px.bar(sub_pop.sort_values("rev_b"), x="rev_b", y="router_subscription", orientation="h",
                 title="Router Revenue by Subscription", color_discrete_sequence=[GLO_GREEN], labels={"rev_b":"Revenue (₦B)"})
    fig.update_xaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
c3, c4 = st.columns(2, gap="small")
with c3:
    fig = px.bar(sub_pop.sort_values("churn_rate"), x="churn_rate", y="router_subscription", orientation="h",
                 title="Router Churn Rate by Subscription", color_discrete_sequence=[DANGER])
    fig.update_xaxes(tickformat=".0%")
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")
with c4:
    rtype = routers.groupby("router_type").agg(customers=("customer_id","count"), revenue=("total_revenue","sum"), churned=("churn_status",lambda s:(s=="Churned").sum())).reset_index()
    rtype["churn_rate"] = rtype["churned"]/rtype["customers"]
    fig = px.bar(rtype, x="router_type", y="customers", title="Router Customers by Router Type", color="router_type", color_discrete_sequence=COLOR_SEQ)
    chart_panel(fig, height=300, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
matrix = routers.groupby(["router_type","router_subscription"]).agg(
    customers=("customer_id","count"), revenue=("total_revenue","sum"), churned=("churn_status",lambda s:(s=="Churned").sum())
).reset_index()
matrix["churn_rate"] = matrix["churned"] / matrix["customers"]
fig = px.density_heatmap(matrix, x="router_subscription", y="router_type", z="customers", color_continuous_scale="Greens",
                         title="Router Type → Subscription: Customers", text_auto=True)
chart_panel(fig, height=300, config=chart_cfg)

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
matrix["rev_b"] = matrix["revenue"] / 1e9
c5, c6 = st.columns(2, gap="small")
with c5:
    fig = px.bar(matrix.sort_values("rev_b", ascending=False), x="router_subscription", y="rev_b", color="router_type", barmode="group",
                 title="Revenue by Router Type and Subscription", color_discrete_sequence=COLOR_SEQ, labels={"rev_b":"Revenue (₦B)"})
    fig.update_yaxes(tickprefix="₦", ticksuffix="B", tickformat=".1f")
    chart_panel(fig, height=310, config=chart_cfg, legend="bottom")
with c6:
    fig = px.bar(matrix.sort_values("churn_rate", ascending=False), x="router_subscription", y="churn_rate", color="router_type", barmode="group",
                 title="Churn Rate by Router Type and Subscription", color_discrete_sequence=COLOR_SEQ)
    fig.update_yaxes(tickformat=".0%")
    chart_panel(fig, height=310, config=chart_cfg, legend="bottom")

st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
st.markdown("**Router Subscription Detail**")
detail = sub_pop.copy().sort_values("customers", ascending=False)
detail["Revenue"] = detail["revenue"].map(fmt_naira)
detail["Churn Rate"] = (detail["churn_rate"]*100).map(lambda x:f"{x:.1f}%")
st.dataframe(detail[["router_subscription","customers","Revenue","Churn Rate"]].rename(columns={"router_subscription":"Router Subscription","customers":"Customers"}), use_container_width=True, hide_index=True)
