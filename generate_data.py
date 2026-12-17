from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "raw" / "transactions.csv"

def generate_transactions(n=12000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.round(rng.lognormal(mean=5.0, sigma=1.0, size=n), 2)
    hour = rng.integers(0, 24, n)
    day = rng.integers(0, 7, n)
    txn_type = rng.choice(["purchase", "transfer", "withdrawal", "online"], n,
                          p=[0.48, 0.22, 0.12, 0.18])
    location_risk = rng.beta(2, 5, n)
    device_risk = rng.beta(2, 6, n)
    international = rng.binomial(1, 0.08, n)
    velocity = rng.poisson(1.4, n)

    # Synthetic risk relationship; intentionally imperfect and for demonstration only.
    logit = (-6.2 + 0.006 * np.minimum(amount, 1500)
             + 2.0 * (hour <= 4) + 2.2 * location_risk
             + 2.8 * device_risk + 1.5 * international
             + 0.35 * velocity
             + 0.8 * np.isin(txn_type, ["transfer", "online"]))
    probability = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, np.clip(probability, 0, 0.75))

    df = pd.DataFrame({
        "transaction_id": [f"TXN{i:07d}" for i in range(1, n + 1)],
        "amount": amount,
        "transaction_type": txn_type,
        "hour": hour,
        "day_of_week": day,
        "location_risk": np.round(location_risk, 4),
        "device_risk": np.round(device_risk, 4),
        "international": international,
        "transactions_last_hour": velocity,
        "is_fraud": fraud
    })
    # Add a small amount of realistic data-quality noise for cleaning practice.
    if n > 100:
        df.loc[rng.choice(df.index, size=max(1, n // 500), replace=False), "amount"] = np.nan
    return df

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate_transactions()
    data.to_csv(OUT, index=False)
    print(f"Created {len(data):,} synthetic transactions: {OUT}")
    print("Fraud prevalence:", round(data["is_fraud"].mean() * 100, 2), "%")
