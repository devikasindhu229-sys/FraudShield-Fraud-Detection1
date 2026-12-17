from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "clean_transactions.csv"
REPORTS = ROOT / "reports"

def run_eda():
    if not DATA.exists():
        raise FileNotFoundError("Run python data_cleaning.py first.")
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    sns.set_theme(style="whitegrid")

    counts = df["is_fraud"].map({0: "Legitimate", 1: "Fraud"}).value_counts()
    plt.figure(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values)
    plt.title("Transaction class distribution")
    plt.ylabel("Number of transactions")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_distribution.png", dpi=150)
    plt.close()

    if "amount" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="is_fraud", y="amount")
        plt.yscale("log")
        plt.title("Transaction amount by class (log scale)")
        plt.xlabel("Fraud (1) vs legitimate (0)")
        plt.tight_layout()
        plt.savefig(REPORTS / "amount_by_class.png", dpi=150)
        plt.close()

    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] > 1:
        plt.figure(figsize=(min(14, numeric.shape[1] + 3), 9))
        sns.heatmap(numeric.corr(), cmap="coolwarm", center=0)
        plt.title("Numeric feature correlation")
        plt.tight_layout()
        plt.savefig(REPORTS / "correlation_heatmap.png", dpi=150)
        plt.close()

    print("EDA complete. Charts saved in reports/")
    print(df.groupby("is_fraud").size().rename("transactions"))

if __name__ == "__main__":
    run_eda()
