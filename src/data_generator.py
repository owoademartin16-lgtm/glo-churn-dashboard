"""Glo Nigeria telecom data generator.

Generates realistic, interconnected customer, monthly activity, and network-time
datasets for demonstration/portfolio purposes only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42

STATES = [
    "Lagos", "Abuja/FCT", "Rivers", "Oyo", "Kano", "Kaduna", "Ogun", "Enugu",
    "Delta", "Edo", "Anambra", "Abia", "Kwara", "Osun", "Ondo", "Akwa Ibom",
    "Cross River", "Plateau", "Benue", "Niger",
]

# Realistic uneven distribution (weights sum to 1)
STATE_WEIGHTS = np.array([
    0.20, 0.08, 0.07, 0.07, 0.07, 0.05, 0.06, 0.04,
    0.04, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03,
    0.02, 0.02, 0.025, 0.025,
], dtype=float)
STATE_WEIGHTS = STATE_WEIGHTS / STATE_WEIGHTS.sum()

CITIES = {
    "Lagos": ["Ikeja", "Lekki", "Surulere", "Yaba", "Ikorodu"],
    "Abuja/FCT": ["Garki", "Wuse", "Maitama", "Kubwa", "Gwagwalada"],
    "Rivers": ["Port Harcourt", "Obio-Akpor", "Bonny"],
    "Oyo": ["Ibadan", "Ogbomosho", "Oyo Town"],
    "Kano": ["Kano Municipal", "Fagge", "Nassarawa"],
    "Kaduna": ["Kaduna North", "Kaduna South", "Zaria"],
    "Ogun": ["Abeokuta", "Sagamu", "Ota"],
    "Enugu": ["Enugu", "Nsukka", "Agbani"],
    "Delta": ["Warri", "Asaba", "Sapele"],
    "Edo": ["Benin City", "Ekpoma", "Auchi"],
    "Anambra": ["Awka", "Onitsha", "Nnewi"],
    "Abia": ["Umuahia", "Aba", "Ohafia"],
    "Kwara": ["Ilorin", "Offa", "Jebba"],
    "Osun": ["Osogbo", "Ile-Ife", "Ilesa"],
    "Ondo": ["Akure", "Ondo City", "Owo"],
    "Akwa Ibom": ["Uyo", "Eket", "Ikot Ekpene"],
    "Cross River": ["Calabar", "Ikom", "Ogoja"],
    "Plateau": ["Jos", "Bukuru", "Pankshin"],
    "Benue": ["Makurdi", "Gboko", "Otukpo"],
    "Niger": ["Minna", "Bida", "Suleja"],
}

# State-level network quality modifier: higher = worse network conditions.
STATE_NETWORK_STRESS = {
    "Lagos": 0.62, "Abuja/FCT": 0.35, "Rivers": 0.55, "Oyo": 0.48, "Kano": 0.50,
    "Kaduna": 0.52, "Ogun": 0.45, "Enugu": 0.42, "Delta": 0.53, "Edo": 0.50,
    "Anambra": 0.47, "Abia": 0.49, "Kwara": 0.44, "Osun": 0.43, "Ondo": 0.46,
    "Akwa Ibom": 0.51, "Cross River": 0.54, "Plateau": 0.47, "Benue": 0.56, "Niger": 0.58,
}

DEVICE_TYPES = ["Smartphone", "Feature Phone", "4G Router", "MiFi", "Other"]
DEVICE_WEIGHTS = [0.58, 0.12, 0.16, 0.10, 0.04]

SUBSCRIPTION_PLANS = {
    "Daily Data": {"allowance": 1.5, "base_revenue": 3500, "data_mult": 0.45},
    "Weekly Data": {"allowance": 7, "base_revenue": 5500, "data_mult": 0.65},
    "Monthly Data": {"allowance": 20, "base_revenue": 8500, "data_mult": 0.85},
    "Unlimited": {"allowance": 120, "base_revenue": 18000, "data_mult": 1.4},
    "Voice + Data": {"allowance": 15, "base_revenue": 10000, "data_mult": 0.8},
    "Router Monthly": {"allowance": 100, "base_revenue": 22000, "data_mult": 1.6},
    "Router Unlimited": {"allowance": 250, "base_revenue": 35000, "data_mult": 2.2},
    "MiFi Data": {"allowance": 60, "base_revenue": 15000, "data_mult": 1.2},
    "Business Data": {"allowance": 180, "base_revenue": 42000, "data_mult": 2.0},
}

ROUTER_SUBSCRIPTIONS = ["Router Monthly", "Router Unlimited", "MiFi Data", "Business Data", "Monthly Data"]
ROUTER_SUB_WEIGHTS = [0.34, 0.24, 0.18, 0.14, 0.10]  # Monthly Data possible but less common

NON_ROUTER_SUBSCRIPTIONS = ["Daily Data", "Weekly Data", "Monthly Data", "Unlimited", "Voice + Data", "MiFi Data", "Business Data"]
NON_ROUTER_SUB_WEIGHTS = [0.12, 0.15, 0.30, 0.12, 0.20, 0.06, 0.05]

MONTHS = pd.period_range("2025-12", periods=12, freq="M")
MONTH_LABELS = [p.strftime("%b %Y") for p in MONTHS]
MONTH_STARTS = [p.to_timestamp() for p in MONTHS]

CHURN_REASONS = [
    "Poor signal coverage",
    "Network congestion",
    "Slow internet speed",
    "Frequent network downtime",
    "High data prices",
    "Better competitor offer",
    "Poor customer service",
    "Relocated",
    "Low usage",
    "Other",
]

SIGNAL_LEVELS = ["Excellent", "Good", "Average", "Poor", "Very Poor"]
CONGESTION_LEVELS = ["Low", "Moderate", "High", "Severe"]
TIME_PERIODS = ["Early Morning", "Morning", "Afternoon", "Evening Peak", "Late Night"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _rng(seed: int = RANDOM_SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _weighted_choice(rng: np.random.Generator, items, weights, size):
    probs = np.array(weights, dtype=float)
    probs = probs / probs.sum()
    return rng.choice(items, size=size, p=probs)


def _signal_from_score(score: float) -> str:
    # score: 0 best, 1 worst
    if score < 0.18:
        return "Excellent"
    if score < 0.38:
        return "Good"
    if score < 0.60:
        return "Average"
    if score < 0.80:
        return "Poor"
    return "Very Poor"


def _congestion_from_util(util: float) -> str:
    if util < 45:
        return "Low"
    if util < 65:
        return "Moderate"
    if util < 82:
        return "High"
    return "Severe"


def _time_period(hour: int) -> str:
    if 0 <= hour <= 5:
        return "Early Morning"
    if 6 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    if 17 <= hour <= 21:
        return "Evening Peak"
    return "Late Night"


def generate_customers(n_customers: int = 30000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = _rng(seed)
    states = _weighted_choice(rng, STATES, STATE_WEIGHTS, n_customers)
    cities = [rng.choice(CITIES[s]) for s in states]

    age = np.clip(rng.normal(37, 11, n_customers), 18, 75).astype(int)
    gender = _weighted_choice(rng, ["Male", "Female"], [0.56, 0.44], n_customers)

    primary_device = _weighted_choice(rng, DEVICE_TYPES, DEVICE_WEIGHTS, n_customers)
    customer_type = np.where(
        np.isin(primary_device, ["4G Router", "MiFi"]),
        _weighted_choice(rng, ["SME", "Home User", "Enterprise"], [0.35, 0.55, 0.10], n_customers),
        _weighted_choice(rng, ["Individual", "SME", "Home User"], [0.78, 0.15, 0.07], n_customers),
    )

    # Acquisition spread across 24 months before and during window
    acq_offset = rng.integers(0, 24, n_customers)
    acquisition_month = [ (MONTHS[0] - acq_offset[i]).strftime("%b %Y") for i in range(n_customers) ]
    tenure_months = np.clip(rng.integers(1, 72, n_customers) + (12 - acq_offset // 2), 1, 120)

    device_count = np.ones(n_customers, dtype=int)
    multi_mask = rng.random(n_customers) < np.where(np.isin(primary_device, ["4G Router", "MiFi"]), 0.45, 0.22)
    device_count[multi_mask] = rng.integers(2, 5, multi_mask.sum())

    router_count = np.where(np.isin(primary_device, ["4G Router", "MiFi"]), 1, 0)
    extra_router = (device_count > 1) & (rng.random(n_customers) < 0.12)
    router_count = router_count + extra_router.astype(int)
    mifi_mask = primary_device == "MiFi"
    router_count[mifi_mask] = np.maximum(router_count[mifi_mask], 1)

    smartphone_count = np.where(primary_device == "Smartphone", 1, 0)
    feature_phone_count = np.where(primary_device == "Feature Phone", 1, 0)
    # distribute remaining devices
    remaining = device_count - router_count - smartphone_count - feature_phone_count
    for i in np.where(remaining > 0)[0]:
        rem = remaining[i]
        add_smart = rng.integers(0, rem + 1)
        add_feat = rem - add_smart
        smartphone_count[i] += add_smart
        feature_phone_count[i] += int(add_feat * (0.6 if rng.random() < 0.3 else 0.2))
        # any leftover goes to smartphone/other implicitly via counts; keep simple
        smartphone_count[i] += rem - add_smart - int(add_feat * (0.6 if rng.random() < 0.3 else 0.2))
    smartphone_count = np.maximum(smartphone_count, 0)
    feature_phone_count = np.maximum(feature_phone_count, 0)
    active_sim_count = np.clip(rng.integers(1, 4, n_customers) + (device_count > 2).astype(int), 1, 5)

    device_status = _weighted_choice(rng, ["Active", "Intermittent", "Inactive"], [0.88, 0.09, 0.03], n_customers)

    # Subscription assignment
    is_router = router_count > 0
    subscription_plan = np.empty(n_customers, dtype=object)
    subscription_plan[is_router] = _weighted_choice(rng, ROUTER_SUBSCRIPTIONS, ROUTER_SUB_WEIGHTS, is_router.sum())
    subscription_plan[~is_router] = _weighted_choice(rng, NON_ROUTER_SUBSCRIPTIONS, NON_ROUTER_SUB_WEIGHTS, (~is_router).sum())

    # Router details
    router_type = np.where(router_count > 0, _weighted_choice(rng, ["4G Router", "MiFi", "Home Router"], [0.52, 0.30, 0.18], n_customers), "None")
    router_type = np.where(primary_device == "MiFi", "MiFi", router_type)
    router_type = np.where(primary_device == "4G Router", _weighted_choice(rng, ["4G Router", "Home Router"], [0.75, 0.25], n_customers), router_type)

    # base revenue and usage by plan + device
    plan_base_rev = np.array([SUBSCRIPTION_PLANS[p]["base_revenue"] for p in subscription_plan], dtype=float)
    plan_allowance = np.array([SUBSCRIPTION_PLANS[p]["allowance"] for p in subscription_plan], dtype=float)
    plan_data_mult = np.array([SUBSCRIPTION_PLANS[p]["data_mult"] for p in subscription_plan], dtype=float)

    device_rev_mult = np.where(primary_device == "4G Router", 1.35,
                        np.where(primary_device == "MiFi", 1.20,
                        np.where(primary_device == "Smartphone", 1.0,
                        np.where(primary_device == "Feature Phone", 0.55, 0.75))))
    device_data_mult = np.where(primary_device == "4G Router", 2.2,
                         np.where(primary_device == "MiFi", 1.7,
                         np.where(primary_device == "Smartphone", 1.0,
                         np.where(primary_device == "Feature Phone", 0.25, 0.6))))

    state_stress = np.array([STATE_NETWORK_STRESS[s] for s in states], dtype=float)
    city_factor = rng.normal(1.0, 0.08, n_customers)

    monthly_revenue = plan_base_rev * device_rev_mult * city_factor * rng.normal(1.0, 0.12, n_customers)
    monthly_revenue = np.clip(monthly_revenue, 1500, 120000).round(-2)

    monthly_data_usage_gb = plan_allowance * plan_data_mult * device_data_mult * rng.normal(0.75, 0.20, n_customers)
    monthly_data_usage_gb = np.clip(monthly_data_usage_gb, 0.2, 450).round(2)

    monthly_voice_minutes = np.where(
        primary_device == "Feature Phone",
        rng.normal(420, 120, n_customers),
        np.where(np.isin(primary_device, ["4G Router", "MiFi"]), rng.normal(90, 50, n_customers), rng.normal(260, 110, n_customers))
    )
    monthly_voice_minutes = np.clip(monthly_voice_minutes, 0, 1500).round(0)
    monthly_sms = np.clip(rng.normal(45, 30, n_customers) + np.where(primary_device == "Feature Phone", 40, 0), 0, 400).astype(int)

    router_subscription = np.where(router_count > 0, subscription_plan, "None")
    router_monthly_revenue = np.where(router_count > 0, monthly_revenue * rng.uniform(0.65, 1.0, n_customers), 0).round(-2)
    router_data_usage_gb = np.where(router_count > 0, monthly_data_usage_gb * rng.uniform(0.7, 1.0, n_customers), 0).round(2)
    router_status = np.where(router_count > 0, _weighted_choice(rng, ["Active", "Intermittent", "Inactive"], [0.86, 0.10, 0.04], n_customers), "None")
    router_id = np.where(router_count > 0, [f"RTR-{i+1:06d}" for i in range(n_customers)], "None")

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i+1:06d}" for i in range(n_customers)],
        "age": age,
        "gender": gender,
        "state": states,
        "city": cities,
        "customer_type": customer_type,
        "acquisition_month": acquisition_month,
        "tenure_months": tenure_months,
        "device_type": primary_device,
        "device_count": device_count,
        "active_sim_count": active_sim_count,
        "router_count": router_count,
        "smartphone_count": smartphone_count,
        "feature_phone_count": feature_phone_count,
        "primary_device": primary_device,
        "device_status": device_status,
        "subscription_type": subscription_plan,
        "subscription_plan": subscription_plan,
        "monthly_data_allowance_gb": plan_allowance,
        "monthly_data_usage_gb": monthly_data_usage_gb,
        "monthly_voice_minutes": monthly_voice_minutes,
        "monthly_sms": monthly_sms,
        "monthly_revenue": monthly_revenue,
        "annual_revenue": (monthly_revenue * 12).round(-2),
        "subscription_start_date": [ (MONTH_STARTS[0] - pd.DateOffset(months=int(acq_offset[i] % 18))).date().isoformat() for i in range(n_customers) ],
        "subscription_status": _weighted_choice(rng, ["Active", "Suspended", "Pending"], [0.93, 0.05, 0.02], n_customers),
        "router_id": router_id,
        "router_type": router_type,
        "router_subscription": router_subscription,
        "router_monthly_revenue": router_monthly_revenue,
        "router_data_usage_gb": router_data_usage_gb,
        "router_status": router_status,
        "_state_network_stress": state_stress,
        "_plan_data_mult": plan_data_mult,
        "_device_data_mult": device_data_mult,
    })
    return df


def _month_seasonality(month_idx: int) -> float:
    # 0..11, slight variation across the 12-month window
    return [0.98, 0.99, 1.00, 1.01, 1.02, 1.00, 0.99, 1.00, 1.03, 1.04, 1.02, 1.01][month_idx]


def generate_monthly_activity(customers: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = _rng(seed + 1)
    n = len(customers)
    m = len(MONTHS)
    cust_idx = np.repeat(np.arange(n), m)
    month_idx = np.tile(np.arange(m), n)

    base = customers.iloc[cust_idx].reset_index(drop=True)
    month_labels = np.array(MONTH_LABELS)[month_idx]
    month_starts = np.array(MONTH_STARTS, dtype="datetime64[ns]")[month_idx]

    state_stress = base["_state_network_stress"].to_numpy(dtype=float)
    device = base["primary_device"].to_numpy()
    router_cnt = base["router_count"].to_numpy(dtype=float)
    tenure = base["tenure_months"].to_numpy(dtype=float)
    base_rev = base["monthly_revenue"].to_numpy(dtype=float)
    base_data = base["monthly_data_usage_gb"].to_numpy(dtype=float)

    # Time-varying network experience. Router users slightly different indoor experience.
    season = np.array([_month_seasonality(i) for i in month_idx], dtype=float)
    random_net = rng.normal(0, 0.08, len(base))
    device_net_penalty = np.where(device == "Feature Phone", 0.03,
                           np.where(device == "4G Router", 0.04,
                           np.where(device == "MiFi", 0.03, 0.0)))
    network_stress = np.clip(state_stress * season + random_net + device_net_penalty, 0.05, 0.99)

    # Signal quality score 0 good -> 1 bad
    signal_score = np.clip(network_stress * rng.uniform(0.85, 1.15, len(base)) + rng.normal(0, 0.05, len(base)), 0, 1)
    signal_quality = np.array([_signal_from_score(s) for s in signal_score], dtype=object)

    # Congestion/utilization: peak in busy states and certain months, more for heavy users
    usage_pressure = np.clip(base_data / np.maximum(base["monthly_data_allowance_gb"].to_numpy(dtype=float), 1), 0.2, 2.0)
    network_utilization_pct = np.clip(35 + network_stress * 35 + usage_pressure * 12 + rng.normal(0, 7, len(base)), 15, 99)
    congestion_score = np.clip(network_utilization_pct / 100 * 0.75 + network_stress * 0.25 + rng.normal(0, 0.04, len(base)), 0, 1)
    congestion_level = np.array([_congestion_from_util(u) for u in network_utilization_pct], dtype=object)

    # Performance metrics impacted by signal and congestion
    download_speed_mbps = np.clip(rng.normal(28, 6, len(base)) * (1.25 - signal_score * 0.7) * (1.15 - congestion_score * 0.6) + np.where(router_cnt > 0, 2.5, 0), 0.5, 80)
    upload_speed_mbps = np.clip(download_speed_mbps * rng.uniform(0.25, 0.45, len(base)) + rng.normal(0, 0.4, len(base)), 0.1, 30)
    latency_ms = np.clip(rng.normal(45, 10, len(base)) + signal_score * 90 + congestion_score * 70 + rng.normal(0, 8, len(base)), 15, 350)
    dropped_call_rate = np.clip(rng.normal(1.2, 0.4, len(base)) + signal_score * 5.5 + congestion_score * 2.5, 0, 15)
    network_downtime_hours = np.clip(rng.gamma(1.6, 1.3, len(base)) * (0.5 + signal_score * 1.8 + congestion_score * 1.2) - 0.5, 0, 48)

    network_complaints = rng.poisson(np.clip(0.15 + signal_score * 1.8 + congestion_score * 1.4 + network_downtime_hours * 0.06, 0.01, 6))
    customer_service_complaints = rng.poisson(np.clip(0.08 + network_complaints * 0.35 + rng.normal(0.05, 0.03, len(base)), 0.01, 4))

    # Churn probability - meaningful relationships
    price_pressure = np.clip((base_rev - 12000) / 35000, -0.2, 0.8)
    tenure_protect = np.clip(tenure / 120, 0, 1)
    low_usage = np.clip((8 - base_data) / 20, 0, 1)
    complaint_pressure = np.clip((network_complaints + customer_service_complaints) / 8, 0, 1)
    poor_signal_flag = (signal_score > 0.72).astype(float)
    slow_speed_flag = (download_speed_mbps < 8).astype(float)

    churn_logit = (
        -3.55
        + signal_score * 1.8
        + congestion_score * 1.1
        + slow_speed_flag * 0.55
        + np.clip(network_downtime_hours / 20, 0, 1) * 0.7
        + np.clip(dropped_call_rate / 10, 0, 1) * 0.5
        + complaint_pressure * 1.2
        + price_pressure * 0.35
        + low_usage * 0.2
        - tenure_protect * 1.0
        - np.where(np.isin(base["customer_type"].to_numpy(), ["SME", "Enterprise"]), 0.15, 0.0)
        + rng.normal(0, 0.35, len(base))
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    # Monthly hazard calibrated for realistic annual churn (~15-25%) over 12 months.
    churn_prob = np.clip(churn_prob * 0.085, 0.0005, 0.08)

    monthly_churn_draw = rng.random(len(base))
    churn_event = monthly_churn_draw < churn_prob

    # Enforce one churn event per customer - first event wins
    churn_event_df = pd.DataFrame({"cust": cust_idx, "month": month_idx, "event": churn_event})
    first_churn = churn_event_df[churn_event_df["event"]].groupby("cust")["month"].min()
    churn_month = np.full(n, 99, dtype=int)
    churn_month[first_churn.index.to_numpy()] = first_churn.to_numpy(dtype=int)

    cust_month_churn = churn_month[cust_idx]
    churned_this_month = month_idx == cust_month_churn
    active_status = np.where(month_idx < cust_month_churn, "Active", "Churned")
    churn_status = np.where(active_status == "Churned", "Churned", "Active")

    # Revenue/usage become 0 after churn; before churn, vary around base
    active_mask = active_status == "Active"
    rev_noise = rng.normal(1.0, 0.08, len(base)) * season
    usage_noise = rng.normal(1.0, 0.10, len(base)) * (1.05 - signal_score * 0.15) * (1.03 - congestion_score * 0.1)
    monthly_revenue = np.where(active_mask, np.clip(base_rev * rev_noise, 1000, 150000).round(-2), 0.0)
    monthly_data_usage_gb = np.where(active_mask, np.clip(base_data * usage_noise, 0, 600).round(2), 0.0)
    monthly_voice_minutes = np.where(active_mask, np.clip(base["monthly_voice_minutes"].to_numpy(dtype=float) * rng.normal(1.0, 0.12, len(base)), 0, 2000).round(0), 0.0)

    # Churn reason only on churn month
    churn_reason = np.array(["Active"] * len(base), dtype=object)
    churn_month_rows = np.where(churned_this_month)[0]
    if len(churn_month_rows) > 0:
        for r_i in churn_month_rows:
            churn_reason[r_i] = _pick_churn_reason(
                signal_score[r_i], congestion_score[r_i], download_speed_mbps[r_i],
                network_downtime_hours[r_i], dropped_call_rate[r_i],
                network_complaints[r_i], customer_service_complaints[r_i],
                price_pressure[r_i], tenure[r_i], base_data[r_i], rng
            )

    # At-risk flag for active customers (for analysis convenience)
    at_risk_score = (
        signal_score * 0.28 + congestion_score * 0.22 + complaint_pressure * 0.22 +
        np.clip(network_downtime_hours / 24, 0, 1) * 0.12 + price_pressure * 0.08 +
        np.clip(dropped_call_rate / 12, 0, 1) * 0.08
    )
    customer_state = np.where(churn_status == "Churned", "Churned",
                       np.where(at_risk_score > 0.55, "At Risk", "Active"))

    df = pd.DataFrame({
        "customer_id": base["customer_id"].to_numpy(),
        "month": month_labels,
        "month_start": month_starts,
        "month_index": month_idx,
        "state": base["state"].to_numpy(),
        "city": base["city"].to_numpy(),
        "device_type": device,
        "subscription_type": base["subscription_type"].to_numpy(),
        "customer_type": base["customer_type"].to_numpy(),
        "active_status": active_status,
        "churn_status": churn_status,
        "customer_state": customer_state,
        "churn_reason": churn_reason,
        "monthly_revenue": monthly_revenue,
        "data_usage_gb": monthly_data_usage_gb,
        "voice_usage_minutes": monthly_voice_minutes,
        "network_complaints": network_complaints,
        "customer_service_complaints": customer_service_complaints,
        "downtime_hours": network_downtime_hours.round(2),
        "signal_quality": signal_quality,
        "signal_score": signal_score.round(4),
        "download_speed_mbps": download_speed_mbps.round(2),
        "upload_speed_mbps": upload_speed_mbps.round(2),
        "latency_ms": latency_ms.round(1),
        "network_utilization_pct": network_utilization_pct.round(1),
        "congestion_level": congestion_level,
        "congestion_score": congestion_score.round(4),
        "dropped_call_rate": dropped_call_rate.round(2),
        "at_risk_score": at_risk_score.round(4),
    })
    return df


def _pick_churn_reason(signal, congestion, speed, downtime, drops, net_complaints, svc_complaints, price_pressure, tenure, usage, rng):
    # Build weighted reason probabilities from actual conditions.
    weights = {
        "Poor signal coverage": 0.6 + signal * 5.0,
        "Network congestion": 0.4 + congestion * 4.2,
        "Slow internet speed": 0.4 + max(0, (12 - speed) / 12) * 4.0,
        "Frequent network downtime": 0.3 + min(downtime / 12, 1.0) * 4.5,
        "High data prices": 0.5 + max(0, price_pressure) * 3.0,
        "Better competitor offer": 0.8 + (0.8 if tenure < 12 else 0.2) + signal * 0.8,
        "Poor customer service": 0.3 + min(svc_complaints / 3, 1.0) * 3.5 + min(net_complaints / 4, 1.0) * 0.5,
        "Relocated": 0.25 + (0.15 if tenure < 18 else 0.05),
        "Low usage": 0.2 + max(0, (10 - usage) / 10) * 2.8,
        "Other": 0.35,
    }
    reasons = list(weights.keys())
    probs = np.array(list(weights.values()), dtype=float)
    probs = probs / probs.sum()
    return str(rng.choice(reasons, p=probs))


def generate_network_time_series(customers: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate hourly network observations across the 12-month window.

    This is an aggregate/network-conditions table (not per-customer-per-hour) to
    keep size practical while still supporting time/day/state/device analysis.
    """
    rng = _rng(seed + 2)
    # Sample representative states and device types for time patterns.
    states = STATES
    devices = DEVICE_TYPES
    rows = []
    # Use weekly observations per month to keep manageable: 4 sample dates/month
    for mi, month_start in enumerate(MONTH_STARTS):
        month_name = MONTH_LABELS[mi]
        days_in_month = pd.Period(month_start, freq="M").days_in_month
        sample_days = sorted(rng.choice(np.arange(1, days_in_month + 1), size=4, replace=False))
        for day in sample_days:
            date = month_start + pd.Timedelta(days=int(day - 1))
            dow = date.dayofweek
            dow_name = DAY_NAMES[dow]
            is_weekend = dow >= 5
            for hour in range(24):
                period = _time_period(hour)
                # Time-of-day multipliers for realistic variation
                hour_load = {
                    "Early Morning": 0.35, "Morning": 0.70, "Afternoon": 0.82,
                    "Evening Peak": 1.00, "Late Night": 0.50,
                }[period]
                commute_bump = 0.08 if hour in (7, 8, 18, 19) else 0.0
                lunch_bump = 0.05 if hour in (12, 13) else 0.0
                weekend_bump = 0.06 if is_weekend and period in ("Afternoon", "Evening Peak") else 0.0
                base_util = 38 + 42 * (hour_load + commute_bump + lunch_bump + weekend_bump)
                for state in states:
                    state_stress = STATE_NETWORK_STRESS[state]
                    for device in devices:
                        device_penalty = {"4G Router": 0.03, "MiFi": 0.02, "Smartphone": 0.0, "Feature Phone": 0.02, "Other": 0.01}[device]
                        noise = rng.normal(0, 3.5)
                        util = np.clip(base_util * (0.85 + state_stress * 0.35) + noise, 10, 99)
                        capacity = rng.normal(1000, 80)
                        concurrent_users = int(np.clip(capacity * util / 100 * rng.uniform(0.9, 1.1), 30, 2000))
                        congestion_score = np.clip(util / 100 * 0.75 + state_stress * 0.25, 0, 1)
                        congestion_level = _congestion_from_util(util)
                        signal_score = np.clip(state_stress * 0.7 + congestion_score * 0.25 + device_penalty + rng.normal(0, 0.06), 0.02, 0.99)
                        signal_quality = _signal_from_score(signal_score)
                        download = np.clip(rng.normal(30, 5) * (1.2 - signal_score * 0.65) * (1.15 - congestion_score * 0.55), 0.4, 90)
                        upload = np.clip(download * rng.uniform(0.25, 0.45), 0.1, 35)
                        latency = np.clip(rng.normal(40, 8) + signal_score * 80 + congestion_score * 60, 10, 400)
                        downtime_min = np.clip(rng.gamma(1.3, 2.0) * (signal_score * 3.0 + congestion_score * 2.0), 0, 60)
                        complaints = int(rng.poisson(np.clip(0.03 + signal_score * 0.7 + congestion_score * 0.6 + downtime_min / 120, 0.005, 4)))
                        rows.append({
                            "date": date.date().isoformat(),
                            "month": month_name,
                            "month_index": mi,
                            "day_of_week": dow_name,
                            "hour": hour,
                            "time_period": period,
                            "state": state,
                            "device_type": device,
                            "signal_quality": signal_quality,
                            "signal_score": round(float(signal_score), 4),
                            "download_speed_mbps": round(float(download), 2),
                            "upload_speed_mbps": round(float(upload), 2),
                            "latency_ms": round(float(latency), 1),
                            "network_downtime_minutes": round(float(downtime_min), 2),
                            "network_congestion_level": congestion_level,
                            "concurrent_users": concurrent_users,
                            "network_capacity": round(float(capacity), 1),
                            "network_utilization_pct": round(float(util), 1),
                            "network_complaints": complaints,
                        })
    return pd.DataFrame(rows)


def build_customer_summary(customers: pd.DataFrame, monthly: pd.DataFrame) -> pd.DataFrame:
    """Build one-row-per-customer summary with final status and churn reason."""
    last = monthly.sort_values(["customer_id", "month_index"]).groupby("customer_id").tail(1).copy()
    first = monthly.sort_values(["customer_id", "month_index"]).groupby("customer_id").head(1).copy()

    # Use active/pre-churn months for behavioral features to avoid leakage.
    active_monthly = monthly[monthly["churn_status"] == "Active"].copy()
    agg = active_monthly.groupby("customer_id").agg(
        months_active=("churn_status", "size"),
        avg_monthly_revenue=("monthly_revenue", "mean"),
        total_revenue=("monthly_revenue", "sum"),
        avg_data_usage_gb=("data_usage_gb", "mean"),
        avg_download_speed_mbps=("download_speed_mbps", "mean"),
        avg_upload_speed_mbps=("upload_speed_mbps", "mean"),
        avg_latency_ms=("latency_ms", "mean"),
        avg_downtime_hours=("downtime_hours", "mean"),
        avg_dropped_call_rate=("dropped_call_rate", "mean"),
        total_network_complaints=("network_complaints", "sum"),
        total_service_complaints=("customer_service_complaints", "sum"),
        avg_network_utilization_pct=("network_utilization_pct", "mean"),
        avg_signal_score=("signal_score", "mean"),
        avg_congestion_score=("congestion_score", "mean"),
        poor_signal_months=("signal_quality", lambda s: int(s.isin(["Poor", "Very Poor"]).sum())),
        peak_congestion_months=("congestion_level", lambda s: int(s.isin(["High", "Severe"]).sum())),
    ).reset_index()

    churn_reason = monthly[monthly["churn_reason"] != "Active"].groupby("customer_id")["churn_reason"].first()
    churn_month = monthly[monthly["churn_status"] == "Churned"].groupby("customer_id")["month"].first()

    out = customers.merge(agg, on="customer_id", how="left")
    out = out.merge(last[["customer_id", "churn_status", "customer_state"]], on="customer_id", how="left")
    out["churn_reason"] = out["customer_id"].map(churn_reason).fillna("Active")
    out["churn_month"] = out["customer_id"].map(churn_month).fillna("Not Churned")

    # Clean up internal columns
    out = out.drop(columns=[c for c in out.columns if c.startswith("_")], errors="ignore")
    out["avg_monthly_revenue"] = out["avg_monthly_revenue"].round(2)
    out["total_revenue"] = out["total_revenue"].round(2)
    out["annual_revenue"] = (out["avg_monthly_revenue"] * 12).round(2)
    return out


def generate_all(n_customers: int = 30000, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    customers = generate_customers(n_customers=n_customers, seed=seed)
    monthly = generate_monthly_activity(customers, seed=seed)
    summary = build_customer_summary(customers, monthly)
    network_time = generate_network_time_series(customers, seed=seed)
    return {
        "customers": summary,
        "monthly_activity": monthly,
        "network_time": network_time,
    }


def save_data(data: dict[str, pd.DataFrame], out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "customers": out / "glo_customers.csv",
        "monthly_activity": out / "glo_monthly_activity.csv",
        "network_time": out / "glo_network_time.csv",
    }
    for key, path in paths.items():
        data[key].to_csv(path, index=False)
    return paths


def load_or_generate(data_dir: str | Path, n_customers: int = 30000, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    paths = {
        "customers": data_dir / "glo_customers.csv",
        "monthly_activity": data_dir / "glo_monthly_activity.csv",
        "network_time": data_dir / "glo_network_time.csv",
    }
    if all(p.exists() for p in paths.values()):
        return {k: pd.read_csv(p) for k, p in paths.items()}
    data = generate_all(n_customers=n_customers, seed=seed)
    save_data(data, data_dir)
    return data


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = generate_all()
    paths = save_data(data, root / "data")
    for k, p in paths.items():
        print(f"{k}: {p} ({len(data[k]):,} rows)")
