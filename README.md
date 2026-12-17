# FraudShield – Financial Transaction Fraud Detection & Analytics

An educational end-to-end portfolio project using Python, pandas, scikit-learn, SQLite and Streamlit.

## Features
- Generates a clearly labelled synthetic transaction dataset for an immediate demo.
- Loads a compatible CSV dataset (including the common Kaggle credit-card format).
- Cleans and validates transaction data.
- Performs exploratory analysis and saves charts.
- Trains Logistic Regression and Random Forest models with a stratified train/test split.
- Uses class weighting and reports precision, recall, F1, ROC-AUC and average precision.
- Saves predictions and transaction records to SQLite.
- Provides a Streamlit dashboard with KPIs, charts, filters and a manual transaction scoring form.

> **Important:** The included synthetic data is for software demonstration only. It is not evidence of real-world fraud performance. This project is not a production payment-security system. A real deployment requires validated data, temporal validation, threshold tuning, privacy/security controls, monitoring and human review.

## 1. Setup (Windows PowerShell)

```powershell
cd path\to\FraudShield
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 2. Generate demo data

```powershell
python generate_data.py
```

This creates `data/raw/transactions.csv` with synthetic records.

## 3. Run the pipeline

```powershell
python data_cleaning.py
python eda.py
python train_model.py
```

## 4. Launch dashboard

```powershell
streamlit run app.py
```

## 5. Use a public dataset instead
Download a legally accessible, anonymized transaction CSV and place it at `data/raw/transactions.csv`.
The project supports either:
- Generic columns: `transaction_id, amount, transaction_type, hour, day_of_week, location_risk, device_risk, is_fraud`
- Kaggle-style credit-card columns: `Time, V1...V28, Amount, Class`

For the Kaggle format, `Class` is treated as the target and `Amount` is retained. The synthetic-data-specific engineered columns are not expected in that dataset. The model pipeline detects available numeric/categorical columns automatically.

## Project structure

```text
FraudShield/
├── data/raw/
├── data/processed/
├── models/
├── database/
├── reports/
├── generate_data.py
├── data_cleaning.py
├── eda.py
├── train_model.py
├── fraud_detection.py
├── dashboard.py
├── app.py
├── requirements.txt
└── README.md
```

## Model notes
The training script uses a stratified holdout split and class-weighted models. Fraud detection is usually highly imbalanced, so accuracy is not the primary metric. Review recall, precision, F1, average precision and the confusion matrix. The default threshold is 0.50 and should be tuned to business costs before any real use.🔮 Future Enhancements

Integration with a suitable real-world anonymized transaction dataset.

Advanced anomaly detection techniques.

Improved fraud-risk threshold optimization.

Time-based model validation.

Real-time transaction monitoring.

User authentication and role-based dashboard access.

Model performance monitoring.
👩‍💻 Author

Devika S.

B.Tech Computer Science and Engineering

GitHub: devikasindhu229-sys
