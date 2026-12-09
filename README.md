# 🛡️ Project 4: Credit Card Fraud Detection & Transaction Anomaly Screener

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![CI](https://github.com/Dheeraj23qw/credit-card-fraud-screener/actions/workflows/ci.yml/badge.svg)](https://github.com/Dheeraj23qw/credit-card-fraud-screener/actions/workflows/ci.yml)

> A production-grade Machine Learning fraud screening system tackling **extreme class imbalance** (2% fraud rate) with cost-sensitive classification, engineered risk features, and an interactive Streamlit real-time transaction screening dashboard. Demonstrates the most critical real-world ML challenge in financial technology: catching every fraudulent transaction while minimizing false positives on legitimate cardholders.

📑 **[Technical Architecture & System Specification](./docs/ARCHITECTURE.md)**: Deep dive into cost-sensitive optimization, PR-AUC vs. ROC-AUC mathematical proof, threshold economics, and engineering tradeoffs.

---

## 📌 1. Business Problem & Objective

Credit card fraud costs the global financial industry over **$30 billion annually**. The core ML challenge is **extreme class imbalance** — fraudulent transactions represent less than 2% of all activity. A naive model that always predicts "legitimate" achieves 98% accuracy but catches zero fraud.

**Objective:**
Build a cost-sensitive classification pipeline that maximizes fraud detection recall while controlling false positive rates, and deploy an interactive real-time screening dashboard with explainable risk drivers for each transaction.

---

## 🧠 2. ML Concepts & Techniques Demonstrated

* **Extreme Class Imbalance Handling**: Only 2% of transactions are fraudulent — standard accuracy metrics are meaningless.
* **Cost-Sensitive Learning**: `class_weight="balanced"` (Logistic Regression, Random Forest) and `scale_pos_weight=50` (XGBoost) to penalize missed fraud heavily.
* **Feature Engineering** (5 domain-engineered features):
  * `Is_Night_Transaction`: Late-night fraud window flag (11 PM – 5 AM).
  * `Is_High_Distance`: Geo-anomaly indicator (>100 KM from billing address).
  * `Amount_Log`: Log-scaled transaction amount (handling extreme positive skew).
  * `High_Velocity_Flag`: Rapid card usage (>=5 transactions in 24h).
  * `High_Risk_Category`: Elevated-risk merchant categories (Online Retail, Luxury Goods, Travel).
* **Leakage-Free Pipelines**: Custom `FraudFeatureEngineer` transformer + `ColumnTransformer` (RobustScaler + OneHotEncoder) wrapped in a Scikit-learn `Pipeline`.
* **Model Benchmarking**: 5-Fold Stratified Cross-Validation across **Logistic Regression**, **Balanced Random Forest**, and **XGBoost**.
* **Primary Metric: PR-AUC (Average Precision)**: The gold standard for imbalanced classification — ROC-AUC can be misleadingly high when negatives dominate.
* **Hyperparameter Tuning**: `GridSearchCV` on XGBoost parameters (depth, learning rate, estimators, `scale_pos_weight`) optimizing PR-AUC.
* **Optimal Threshold Tuning**: F1-maximizing decision boundary search across the probability space.
* **Explainable Risk Drivers**: Human-readable per-transaction risk factor indicators.
* **Web Deployment**: Streamlit fraud screening dashboard with gauge charts, preset scenarios, and batch CSV screening.

---

## 🏗️ 3. Architecture & Data Flow

```mermaid
flowchart LR
    A[Synthetic Fraud Dataset<br>10K Transactions, 2% Fraud] --> B[Data Cleaning & Type Formatting]
    B --> C[FraudFeatureEngineer<br>5 Domain Features]
    C --> D[ColumnTransformer Pipeline<br>RobustScaler + OneHotEncoder]
    D --> E[Stratified 5-Fold CV<br>3 Model Benchmark]
    E --> F[XGBoost GridSearchCV<br>PR-AUC Optimization]
    F --> G[Threshold Tuning<br>F1-Maximizing Cutoff]
    G --> H[Serialized Pipeline<br>fraud_pipeline.joblib]
    H --> I[Streamlit Fraud Screener<br>Real-Time Dashboard]
```

---

## 📊 4. Model Evaluation & Comparison

### Cross-Validation Benchmark (5-Fold Stratified, Training Set)

| Model | PR-AUC (Avg Precision) | ROC-AUC | Recall (Fraud Catch Rate) | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cost-Sensitive Logistic Regression** | 0.8926 | 0.9868 | 93.12% | 37.70% | 0.5365 |
| **Balanced Random Forest** | 0.8687 | 0.9905 | 83.75% | 74.51% | 0.7883 |
| **XGBoost (Imbalanced Tuned)** 🏆 | 0.9017 | 0.9909 | 86.25% | 70.28% | 0.7737 |

### Test Set Performance (Held-out 20%)

| Metric | Value |
| :--- | :---: |
| **PR-AUC (Average Precision)** | `0.9429` |
| **ROC-AUC** | `0.9984` |
| **Optimal Decision Threshold (from CV)** | `0.74` |
| **Fraud Detection Recall** | `77.50%` (31/40 frauds caught) |
| **Precision** | `88.57%` |
| **F1-Score** | `0.8267` |
| **Confusion Matrix** | TN=1956, FP=4, FN=9, TP=31 |

---

## 🔍 5. Key Fraud Risk Indicators (Feature Importance)

1. **Recent 24h Transaction Velocity** — `0.3920`: Rapid bursts of card activity are the strongest indicator of compromised credentials.
2. **High-Risk Merchant Category** — `0.1490`: Online Retail, Luxury Goods, Electronics, and Travel categories carry elevated fraud risk.
3. **Online Retail Merchant** — `0.0765`: The single most fraud-prone merchant category.
4. **Distance from Home (KM)** — `0.0670`: Geographic anomaly signal, but not dominant — 40% of fraud happens nearby.
5. **Hour of Day** — `0.0463`: Late-night transactions show mild fraud elevation but significant daytime overlap.

---

## 🖥️ 6. Streamlit Dashboard Features

1. **⚡ Live Transaction Risk Screening**:
   - Interactive sidebar: Amount, Hour, Distance, Merchant Category, Payment Channel, Card Brand, Velocity.
   - 1-click Preset Scenarios: *Compromised Card Burst*, *Legitimate Coffee Purchase*, *Suspicious Micro-Test Charge*, *Travel Airline Booking*.
   - Dynamic Plotly Gauge Chart displaying real-time fraud anomaly score.
   - Color-coded verdict badges: 🚨 DECLINE (>70%), ⚠️ STEP-UP AUTH (35-70%), ✅ APPROVED (<35%).
   - Explainable risk driver breakdown per transaction.

2. **📊 Imbalance Model Leaderboard & PR-AUC**:
   - Cross-validation benchmark table with highlighted best scores.
   - Test set metrics (PR-AUC, Recall, Precision, Confusion Matrix).
   - Top predictive features horizontal bar chart.

3. **📁 Batch Transaction Screening**:
   - CSV upload for bulk fraud screening.
   - Downloadable enriched results with fraud probability and decision columns.

---

## 🚀 7. How to Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
```

| Task | Command |
|:--|:--|
| Train (CV benchmark, tuning, threshold, artifacts) | `python -m fraud_screener.train` |
| Score a sample transaction | `python -m fraud_screener.predict` |
| HTTP API | `uvicorn fraud_screener.api:app --port 8000` → docs at `/docs` |
| Dashboard | `streamlit run app.py` |
| Tests and lint | `pytest` · `ruff check src tests app.py` |
| Container | `docker build -t fraud-screener . && docker run -p 8000:8000 fraud-screener` |

### API

| Method | Path | Purpose |
|:--|:--|:--|
| `GET` | `/health` | Liveness |
| `GET` | `/v1/model` | Model version, decision threshold, held-out metrics |
| `POST` | `/v1/screen` | Score one transaction (optional `threshold` override) |
| `POST` | `/v1/screen/batch` | Score up to 1,000 transactions |

```bash
curl -s localhost:8000/v1/screen -H 'content-type: application/json' -d '{
  "transaction": {"Amount": 2450, "Hour_of_Day": 3.5, "Distance_from_Home_KM": 850,
    "Merchant_Category": "Online Retail", "Transaction_Method": "Online POS", "Card_Type": "Visa",
    "Recent_24h_Transactions": 9, "Risk_Score_V1": -3.2, "Risk_Score_V2": 3.8}}'
```

Every feature is required and range-checked; an invalid or incomplete transaction gets `422`, it is never scored with invented values.

---

## 🛠️ 8. Production Engineering

* **One decision policy everywhere** — `DECLINE` at the out-of-fold tuned threshold, `STEP_UP` (2FA) at half of it, `APPROVE` below. The API, batch scoring and dashboard all use `decide()`, so a verdict can never contradict `is_flagged`.
* **Strict input contract** — Pydantic schema with ranges and enums; unknown fields rejected.
* **Traceable artifacts** — training writes `models/model_metadata.json`: artifact and training-data SHA-256, library versions, threshold, timestamp. The API reports the model version with every response; a test fails if the artifact and its metadata drift apart.
* **Quality gate** — tests re-score the held-out split and fail below PR-AUC 0.85 or recall 0.70.
* **Installable package** — the pickle references `fraud_screener.*`, so it loads anywhere the package is installed (no `sys.path` hacks).
* **Container** — slim, non-root, health-checked; CI builds it and smoke-tests a real request.
* **Privacy** — access logs record method, path, status, latency and request id, never transaction contents.
* **CI** — ruff, formatting and 46 tests on Python 3.11–3.13, plus the Docker build.

---

## 📂 9. Project Structure

```text
credit-card-fraud-screener/
├── src/fraud_screener/
│   ├── config.py           # Paths (env-overridable), batch limit
│   ├── schemas.py          # Transaction input contract
│   ├── data_loader.py      # Synthetic data generator & loader
│   ├── preprocessor.py     # FraudFeatureEngineer, shared cut-offs, ColumnTransformer
│   ├── train.py            # CV benchmark, tuning, threshold, artifacts + metadata
│   ├── predict.py          # Validation, scoring, decision policy, explanations
│   └── api.py              # FastAPI service
├── tests/                  # Features, schema, decisions, inference, API, model quality
├── models/                 # Pipeline, metrics, feature importances, metadata
├── notebooks/              # EDA and experimentation
├── app.py                  # Streamlit dashboard
├── Dockerfile
├── pyproject.toml
└── .github/workflows/ci.yml
```
