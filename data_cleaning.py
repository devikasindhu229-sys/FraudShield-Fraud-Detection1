from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "transactions.csv"
CLEAN = ROOT / "data" / "processed" / "clean_transactions.csv"

def clean_data(input_path=RAW, output_path=CLEAN):
    if not Path(input_path).exists():
        raise FileNotFoundError("Dataset not found. Run: python generate_data.py")
    df = pd.read_csv(input_path)
    df = df.drop_duplicates().copy()

    # Normalize common target names.
    if "Class" in df.columns and "is_fraud" not in df.columns:
        df = df.rename(columns={"Class": "is_fraud"})
    if "Amount" in df.columns and "amount" not in df.columns:
        df = df.rename(columns={"Amount": "amount"})
    if "Time" in df.columns and "time_seconds" not in df.columns:
        df = df.rename(columns={"Time": "time_seconds"})

    if "is_fraud" not in df.columns:
        raise ValueError("Target column missing. Expected 'is_fraud' or Kaggle 'Class'.")
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")
    df = df[df["is_fraud"].isin([0, 1])].copy()
    df["is_fraud"] = df["is_fraud"].astype(int)

    # Fill numeric missing values with medians; categorical with explicit label.
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].fillna("Unknown").astype(str)

    if df["is_fraud"].nunique() < 2:
        raise ValueError("The dataset must contain both fraud (1) and non-fraud (0) rows.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} cleaned rows to {output_path}")
    print(df["is_fraud"].value_counts().rename(index={0: "legitimate", 1: "fraud"}))
    return df

if __name__ == "__main__":
    clean_data()
