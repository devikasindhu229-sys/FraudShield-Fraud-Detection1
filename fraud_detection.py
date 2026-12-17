from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)

def score_transactions(transactions: pd.DataFrame, threshold=0.5):
    model = load_model()
    probabilities = model.predict_proba(transactions)[:, 1]
    result = transactions.copy()
    result["fraud_probability"] = probabilities
    result["predicted_fraud"] = (probabilities >= threshold).astype(int)
    result["risk_level"] = pd.cut(
        probabilities, bins=[-0.001, 0.30, 0.70, 1.0],
        labels=["Low", "Medium", "High"]
    ).astype(str)
    return result
