# 🛡️ Behavioral Fraud Detection System

A machine learning-based fraud detection system that analyzes user behavioral patterns and predicts fraudulent transactions in real-time.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Models
```bash
python model_training.py
```
This will:
- Load and merge datasets
- Engineer 16+ behavioral features
- Train 4 ML models (Logistic Regression, Random Forest, XGBoost, Isolation Forest)
- Save the best model to `model.pkl`
- Generate evaluation plots in `plots/`

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

## 📂 Project Structure

```
├── app.py                   # Streamlit dashboard (3 pages)
├── data_processing.py       # Data loading, cleaning, scaling
├── feature_engineering.py   # Behavioral feature extraction
├── model_training.py        # Model training & evaluation
├── model.pkl                # Saved best model (auto-generated)
├── scaler.pkl               # Saved scaler (auto-generated)
├── model_meta.json          # Model metadata (auto-generated)
├── plots/                   # Evaluation plots (auto-generated)
├── requirements.txt         # Python dependencies
└── README.md
```

## 🧠 Behavioral Features

| Feature | Description |
|---------|-------------|
| `balance_change_ratio` | Fraction of sender balance consumed |
| `amount_to_balance_ratio` | Amount relative to sender's balance |
| `balance_error_orig/dest` | Balance book discrepancies |
| `amount_zscore` | Z-score vs sender's transaction history |
| `sender_txn_count` | Transaction frequency per sender |
| `is_night` | Night-time transaction flag |
| `emptied_account` | Whether account was zeroed out |
| `is_high_risk_type` | TRANSFER/CASH_OUT flag |

## 📊 Dashboard Pages

1. **Dashboard** — KPI cards, fraud distribution, amount histograms, time patterns
2. **Real-Time Prediction** — Input form, risk gauge, SHAP explanations
3. **Model Insights** — Comparison table, confusion matrix, ROC/PR curves, feature importance
