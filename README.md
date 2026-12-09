# Glo Nigeria Customer Churn, Revenue & Network Analytics Dashboard

An end-to-end data science portfolio project that simulates a telecom customer intelligence platform for Glo Nigeria. It connects customer activity, network experience, churn reasons, revenue impact, and machine learning churn prediction in an interactive Streamlit dashboard.

## Business Problem

Telecom operators need to understand:

- **Who is leaving?**
- **Why are they leaving?**
- **When and where are network problems happening?**
- **How much revenue is being lost?**
- **Which customers are likely to leave next?**
- **How much revenue is at risk?**

This dashboard answers those questions through an integrated analytics and prediction workflow:

**Customer Activity → Network Experience → Churn Reasons → Revenue Impact → Churn Prediction → Customer Risk**

## Key Features

- **Telecom dataset** with ~30,000 customers and 12 consecutive months of customer activity.
- **Realistic Nigerian context**: uneven state distribution, city-level detail, and Glo-themed branding.
- **Network experience analytics**: signal quality, congestion, speed, latency, downtime, dropped calls, and complaints.
- **Time-based network analysis**: hourly/day-of-week/month patterns, heatmaps, and network problem timeline.
- **Churn analysis**: churn reasons, state/device/subscription breakdowns, revenue lost to churn.
- **Revenue analytics**: ARPU, monthly trends, router vs SIM-only revenue, revenue at risk.
- **Router analytics**: router type/subscription popularity, revenue, usage, and churn.
- **Churn prediction**: Logistic Regression, Random Forest, and Gradient Boosting compared on Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrix.
- **Risk scoring**: churn probability, Low/Medium/High risk bands, and revenue-at-risk prioritization.
- **Explainable risk**: customer-level risk factor explanations generated from actual feature values.
- **Business insights**: dynamically generated insights based on filtered data.

## Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib

## Project Structure

```text
glo-churn-dashboard/
├── app.py
├── data/
│   ├── glo_customers.csv
│   ├── glo_monthly_activity.csv
│   └── glo_network_time.csv
├── models/
│   ├── churn_model.joblib
│   └── model_bundle.joblib
├── pages/
│   ├── 1_Executive_Overview.py
│   ├── 2_Customer_Churn.py
│   ├── 3_Revenue_Devices.py
│   ├── 4_Network_Performance.py
│   ├── 5_Router_Analytics.py
│   └── 6_Churn_Prediction.py
├── src/
│   ├── data_generator.py
│   ├── data_loader.py
│   ├── insights.py
│   ├── model.py
│   ├── preprocessing.py
│   └── ui.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
└── README.md
```

## Data Generation

The data generator creates three datasets:

1. **`glo_customers.csv`** — customer-level profile, device/subscription, router details, aggregated behavior, churn status/reason.
2. **`glo_monthly_activity.csv`** — 12 months of customer activity with evolving network experience, usage, complaints, and churn state.
3. **`glo_network_time.csv`** — hourly network observations by state/device/month/day for congestion/signal/complaint timeline analysis.

### Realistic Relationships Built In

- **Poor signal ↑** → dropped calls ↑ → complaints ↑ → churn probability ↑
- **Network congestion ↑** → utilization ↑ → speed ↓ → complaints ↑ → churn probability ↑
- **Router/MiFi usage ↑** → data usage ↑ → monthly revenue ↑
- **Tenure ↑** → churn probability ↓ (general protective effect)
- **High price/complaints/poor experience ↑** → churn probability ↑

## Churn Model

### Target
- `churn_status` (Active / Churned, modeled as binary churn target)

### Leakage Prevention
The model uses only pre-churn/active behavioral information. It does **not** use:
- `churn_reason`
- churn date
- post-churn activity
- final outcome-only fields

### Features
Examples include age, tenure, state, device type, device count, subscription type, revenue, data usage, signal/congestion scores, speeds, latency, downtime, dropped calls, complaints, poor-signal months, peak-congestion months, and usage trend.

### Models Compared
- Logistic Regression
- Random Forest
- Gradient Boosting

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

**Recall for the churn class** is emphasized during final model selection because missing likely churners can be costly.

## Dashboard Pages

1. **Executive Overview** — top KPIs, revenue/churn trends, reasons, state/device view, executive summary.
2. **Customer Churn** — churn trends, reasons, state/device/subscription analysis, detailed tables.
3. **Revenue & Devices** — revenue trends, ARPU, device/subscription revenue, router vs SIM-only, revenue at risk.
4. **Network Performance** — speed/signal/congestion/downtime/complaints by hour/day, heatmaps, network timeline.
5. **Router Analytics** — router customers, subscription popularity, revenue, usage, churn, router type × subscription matrix.
6. **Churn Prediction** — model comparison, ROC/confusion matrix, feature importance, risk segmentation, high-risk table, customer risk explanation.

## How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate data and train model (optional, auto-runs on first app load)**
   ```bash
   python -m src.data_generator
   ```

3. **Run the dashboard**
   ```bash
   streamlit run app.py
   ```

The first run may take a few minutes because it generates the dataset and trains the churn models.

## Notes

- Currency is formatted in Nigerian Naira (₦).
- Large values are compacted (e.g., ₦25.4M, ₦1.2B).
- Filters are designed to handle empty results gracefully.
