from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "clean_transactions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

def train():
    if not DATA.exists():
        raise FileNotFoundError("Run python data_cleaning.py first.")
    df = pd.read_csv(DATA)
    y = df["is_fraud"].astype(int)
    drop_cols = ["is_fraud", "transaction_id"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Remove constant columns and unsupported datetime-like fields.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    candidates = {
        "logistic_regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
    }

    results = {}
    best_name, best_score, best_pipeline = None, -1, None
    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "average_precision": float(average_precision_score(y_test, proba)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, output_dict=True, zero_division=0
            )
        }
        results[name] = metrics
        # Average precision is more informative than accuracy for rare fraud.
        if metrics["average_precision"] > best_score:
            best_name, best_score, best_pipeline = name, metrics["average_precision"], pipe

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_DIR / "fraud_model.joblib")
    (REPORT_DIR / "model_metrics.json").write_text(
        json.dumps({"selected_model": best_name, "models": results}, indent=2)
    )

    # Save holdout predictions for dashboard inspection.
    test_out = X_test.copy()
    test_out["actual_fraud"] = y_test.values
    test_out["fraud_probability"] = best_pipeline.predict_proba(X_test)[:, 1]
    test_out["predicted_fraud"] = (test_out["fraud_probability"] >= 0.5).astype(int)
    test_out.to_csv(ROOT / "data" / "processed" / "test_predictions.csv", index=False)

    print("Selected model:", best_name)
    for name, m in results.items():
        print(f"\n{name}: precision={m['precision']:.3f}, recall={m['recall']:.3f}, "
              f"F1={m['f1']:.3f}, ROC-AUC={m['roc_auc']:.3f}, "
              f"PR-AUC={m['average_precision']:.3f}")
    print("Saved model to models/fraud_model.joblib")

if __name__ == "__main__":
    train()
