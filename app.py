"""Glo Nigeria Customer Intelligence Dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Glo Customer Intelligence",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pathlib import Path

import pandas as pd

from src.data_loader import get_data, get_model_bundle, get_scored_customers, get_insights, apply_filters
from src.ui import inject_css, fmt_naira

inject_css()

try:
    st.logo(str(Path(__file__).parent / "assets" / "sidebar_brand.svg"), size="large")
except Exception:
    pass

# Load core assets once per session (page navigation reruns this script).
if "raw_data" not in st.session_state:
    st.session_state["raw_data"] = get_data()
data = st.session_state["raw_data"]
customers = data["customers"]
monthly = data["monthly_activity"]
network_time = data["network_time"]

if "model_bundle" not in st.session_state:
    model_bundle, feat_imp, model_frame = get_model_bundle(customers, monthly)
    scored = get_scored_customers(model_frame, model_bundle["final_model"])
    insights = get_insights(customers, monthly, network_time, scored)
    st.session_state["model_bundle"] = model_bundle
    st.session_state["feat_imp"] = feat_imp
    st.session_state["model_frame"] = model_frame
    st.session_state["raw_scored"] = scored
    st.session_state["insights"] = insights

model_bundle = st.session_state["model_bundle"]
feat_imp = st.session_state["feat_imp"]
model_frame = st.session_state["model_frame"]
scored = st.session_state["raw_scored"]
insights = st.session_state["insights"]

# Sidebar filters
_SIDE_ICONS = {
    "brand": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#006B3C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="15" height="15"><circle cx="12" cy="12" r="2"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49m-8.48-.01a6 6 0 0 1 0-8.49m11.31-2.82a10 10 0 0 1 0 14.14m-14.14 0a10 10 0 0 1 0-14.14"/></svg>',
    "filters": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#006B3C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="15" height="15"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
    "snapshot": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#006B3C" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="15" height="15"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
}


def _side_label(icon: str, text: str) -> None:
    st.html(
        f'<div style="display:flex;align-items:center;gap:7px;margin:2px 0 2px 2px;">'
        f'{_SIDE_ICONS[icon]}'
        f'<span style="font-family:\'IBM Plex Mono\',monospace;font-size:10.5px;font-weight:600;'
        f'letter-spacing:.14em;text-transform:uppercase;color:#61756A;">{text}</span>'
        f'</div>'
    )


with st.sidebar:
    _side_label("brand", "Glo Intelligence")
    st.caption("Customer, revenue, and network intelligence dashboard.")
    st.divider()
    _side_label("filters", "Filters")

    months = ["All Months"] + sorted(monthly["month"].dropna().unique().tolist(), key=lambda x: pd.Timestamp(str(x)) if False else 0)
    # Preserve chronological order
    month_order = monthly[["month", "month_index"]].drop_duplicates().sort_values("month_index")["month"].tolist()
    months = ["All Months"] + month_order

    states = ["All States"] + sorted(customers["state"].unique().tolist())
    sel_state = st.selectbox("State", states, key="f_state")
    cities_for_state = customers["city"].unique().tolist() if sel_state == "All States" else customers.loc[customers["state"] == sel_state, "city"].unique().tolist()
    cities = ["All Cities"] + sorted(cities_for_state)
    sel_city = st.selectbox("City", cities, key="f_city")
    devices = ["All Devices"] + sorted(customers["device_type"].unique().tolist())
    subs = ["All Subscriptions"] + sorted(customers["subscription_type"].unique().tolist())
    statuses = ["All Statuses", "Active", "Churned"]
    risks = ["All Risk Levels", "Low Risk", "Medium Risk", "High Risk"]
    periods = ["All Periods", "Early Morning", "Morning", "Afternoon", "Evening Peak", "Late Night"]

    filters = {
        "month": st.selectbox("Month", months, key="f_month"),
        "state": sel_state,
        "city": sel_city,
        "device_type": st.selectbox("Device Type", devices, key="f_device"),
        "subscription_type": st.selectbox("Subscription Type", subs, key="f_sub"),
        "customer_status": st.selectbox("Customer Status", statuses, key="f_status"),
        "risk_level": st.selectbox("Risk Level", risks, key="f_risk"),
        "time_period": st.selectbox("Time Period", periods, key="f_period"),
    }

    if st.button("Reset Filters", use_container_width=True):
        for k in ["f_month","f_state","f_city","f_device","f_sub","f_status","f_risk","f_period"]:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    st.divider()
    _side_label("snapshot", "Snapshot")
    st.markdown(f"**Customers:** {len(customers):,}")
    st.markdown(f"**Churned:** {(customers['churn_status']=='Churned').sum():,}")
    st.markdown(f"**Revenue at Risk:** {fmt_naira(scored[scored['churn_status']=='Active']['revenue_at_risk'].sum())}")

filter_signature = tuple(filters.values())
if st.session_state.get("filter_signature") != filter_signature or "f_customers" not in st.session_state:
    fc, fm, fn, fs = apply_filters(customers, monthly, network_time, scored, filters)
    st.session_state["f_customers"] = fc
    st.session_state["f_monthly"] = fm
    st.session_state["f_network"] = fn
    st.session_state["f_scored"] = fs
    st.session_state["filters"] = filters
    st.session_state["filter_signature"] = filter_signature

# Navigation
pages = [
    st.Page("pages/1_Executive_Overview.py", title="Executive Overview", icon="📊", default=True),
    st.Page("pages/2_Customer_Churn.py", title="Customer Churn", icon="📉"),
    st.Page("pages/3_Revenue_Devices.py", title="Revenue & Devices", icon="💳"),
    st.Page("pages/4_Network_Performance.py", title="Network Performance", icon="📶"),
    st.Page("pages/5_Router_Analytics.py", title="Router Analytics", icon="📡"),
    st.Page("pages/6_Churn_Prediction.py", title="Churn Prediction", icon="🎯"),
]
pg = st.navigation(pages, position="sidebar")
pg.run()
