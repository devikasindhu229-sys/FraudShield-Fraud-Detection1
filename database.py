
from pathlib import Path
import sqlite3
import pandas as pd

from fraud_detection import score_transactions

# Project paths
ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "clean_transactions.csv"
DB_PATH = ROOT / "database" / "fraud.db"


def create_database():
    """Create SQLite database and transactions table."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                amount REAL,
                transaction_type TEXT,
                actual_fraud INTEGER,
                predicted_fraud INTEGER,
                fraud_probability REAL,
                risk_level TEXT,
                scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    print("Database and transactions table created.")


def save_transactions():
    """Score transactions and save them into SQLite."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run data_cleaning.py first."
        )

    df = pd.read_csv(DATA_PATH)

    # Create transaction IDs if missing
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [
            f"TXN{i:07d}" for i in range(1, len(df) + 1)
        ]

    # Prepare model input
    features = df.drop(
        columns=["is_fraud", "transaction_id"],
        errors="ignore"
    )

    # Generate fraud predictions
    predictions = score_transactions(features)

    # Prepare database records
    records = pd.DataFrame({
        "transaction_id": df["transaction_id"].astype(str),

        "amount": (
            df["amount"]
            if "amount" in df.columns
            else None
        ),

        "transaction_type": (
            df["transaction_type"]
            if "transaction_type" in df.columns
            else "Unknown"
        ),

        "actual_fraud": df["is_fraud"].astype(int),

        "predicted_fraud": predictions[
            "predicted_fraud"
        ].astype(int),

        "fraud_probability": predictions[
            "fraud_probability"
        ].astype(float),

        "risk_level": predictions[
            "risk_level"
        ].astype(str)
    })

    create_database()

    with sqlite3.connect(DB_PATH) as conn:

        # Replace previous demonstration records
        conn.execute("DELETE FROM transactions")

        records.to_sql(
            "transactions",
            conn,
            if_exists="append",
            index=False
        )

        conn.commit()

        total = conn.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

        fraud_count = conn.execute(
            "SELECT COUNT(*) FROM transactions "
            "WHERE predicted_fraud = 1"
        ).fetchone()[0]

    print(f"Saved {total:,} transactions to SQLite.")
    print(f"Predicted fraud alerts: {fraud_count:,}")
    print(f"Database location: {DB_PATH}")


def view_summary():
    """Display database summary."""

    with sqlite3.connect(DB_PATH) as conn:

        summary = pd.read_sql_query("""
            SELECT
                COUNT(*) AS total_transactions,
                SUM(actual_fraud) AS actual_fraud_cases,
                SUM(predicted_fraud) AS predicted_fraud_cases,
                ROUND(AVG(fraud_probability), 4)
                    AS average_fraud_probability
            FROM transactions
        """, conn)

    print("\nDATABASE SUMMARY")
    print(summary.to_string(index=False))


if __name__ == "__main__":

    save_transactions()

    view_summary()
