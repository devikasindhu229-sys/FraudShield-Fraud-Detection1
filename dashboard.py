from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from fraud_detection import score_transactions

ROOT = Path(__file__).resolve().parent
PRED = ROOT / "data" / "processed" / "test_predictions.csv"
METRICS = ROOT / "reports" / "model_metrics.json"
DB_DIR = ROOT / "database"
DB_DIR.mkdir(exist_ok=True)

def show_dashboard():
    st.set_page_config(page_title="FraudShield Analytics", page_icon="🛡️", layout="wide")
    st.title("🛡️ FraudShield")
    st.caption("Financial Transaction Fraud Detection & Analytics | Educational portfolio project")

    if not PRED.exists():
        st.warning("No model predictions found. Run generate_data.py, data_cleaning.py and train_model.py.")
        return

    df = pd.read_csv(PRED)
    if METRICS.exists():
        metrics = json.loads(METRICS.read_text())
        st.caption(f"Selected model: {metrics.get('selected_model', 'Unknown')}")

    total = len(df)
    flagged = int(df["predicted_fraud"].sum())
    actual = int(df["actual_fraud"].sum()) if "actual_fraud" in df else 0
    fraud_rate = flagged / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analysed", f"{total:,}")
    c2.metric("Predicted fraud alerts", f"{flagged:,}")
    c3.metric("Actual fraud in test set", f"{actual:,}")
    c4.metric("Flagged rate", f"{fraud_rate:.2f}%")

    st.subheader("Transaction analysis")
    left, right = st.columns(2)
    with left:
        fig = px.histogram(df, x="fraud_probability", color="predicted_fraud",
                           nbins=30, title="Fraud probability distribution")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        if "amount" in df.columns:
            fig = px.box(df, x="predicted_fraud", y="amount",
                         title="Transaction amount by predicted class")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Amount chart is available when the dataset contains an amount column.")

    st.subheader("Filter flagged transactions")
    threshold = st.slider("Alert threshold", 0.0, 1.0, 0.5, 0.05)
    view = df[df["fraud_probability"] >= threshold].copy()
    st.dataframe(view.head(500), use_container_width=True)
    st.download_button("Download filtered alerts CSV",
                       view.to_csv(index=False).encode("utf-8"),
                       "fraud_alerts.csv", "text/csv")

    st.subheader("Score a new transaction")
    st.write("Enter feature values matching the model's input columns. This form is enabled for the included generic demo schema.")
    if all(c in df.columns for c in ["amount", "transaction_type", "hour", "day_of_week",
                                     "location_risk", "device_risk", "international",
                                     "transactions_last_hour"]):
        with st.form("score_form"):
            amount = st.number_input("Amount", min_value=0.0, value=1500.0)
            transaction_type = st.selectbox("Transaction type", ["purchase", "transfer", "withdrawal", "online"])
            hour = st.slider("Hour", 0, 23, 2)
            day = st.slider("Day of week (0=Mon)", 0, 6, 3)
            location_risk = st.slider("Location risk", 0.0, 1.0, 0.7)
            device_risk = st.slider("Device risk", 0.0, 1.0, 0.7)
            international = st.selectbox("International transaction", [0, 1])
            velocity = st.number_input("Transactions in last hour", 0, 100, 4)
            submitted = st.form_submit_button("Analyse transaction")
        if submitted:
            sample = pd.DataFrame([{
                "amount": amount, "transaction_type": transaction_type, "hour": hour,
                "day_of_week": day, "location_risk": location_risk,
                "device_risk": device_risk, "international": international,
                "transactions_last_hour": velocity
            }])
            try:
                scored = score_transactions(sample)
                p = float(scored.loc[0, "fraud_probability"])
                st.metric("Estimated fraud probability", f"{p:.1%}")
                st.warning("Potentially suspicious – review required.") if p >= 0.5 else st.success("Lower model-estimated risk; this is not a guarantee.")
            except Exception as exc:
                st.error(f"Could not score transaction: {exc}")
    else:
        st.info("Manual scoring form is designed for the generic demo dataset. The dashboard can still display model results for compatible CSV datasets.")

if __name__ == "__main__":
    show_dashboard()
