# 🌾 AI-ML Based LSTM Model for Agri-Horticultural Price Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-red?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

**Predicting prices of pulses & vegetables using Bidirectional LSTM**  
*Aligned with the Department of Consumer Affairs (DoCA), Government of India*

[🚀 Live Demo](#deployment) · [📊 Results](#results) · [🛠 Run Locally](#how-to-run)

</div>

---

## 📌 Overview

Agricultural commodity prices directly impact India's rural economy and food security. This project builds a **Bidirectional LSTM deep learning model** to forecast daily prices of **7 key agri-horticultural commodities** — 30 days into the future — helping policymakers make proactive interventions.

> **DoCA monitors** daily prices of 22 essential commodities across 550 price-reporting centers nationwide and maintains buffer stocks of pulses and onions for strategic market stabilization.

### Commodities Covered

| # | Commodity | Type | Base Price (₹/qtl) |
|---|-----------|------|-------------------|
| 1 | Gram (Chickpea) | Pulse | ~₹4,800 |
| 2 | Tur (Pigeon Pea) | Pulse | ~₹5,500 |
| 3 | Urad (Black Gram) | Pulse | ~₹5,200 |
| 4 | Moong (Green Gram) | Pulse | ~₹6,000 |
| 5 | Masur (Red Lentil) | Pulse | ~₹4,500 |
| 6 | Onion | Vegetable | ~₹1,800 |
| 7 | Potato | Vegetable | ~₹1,200 |

---

## 🎯 Objectives

1. ✅ Accurately forecast commodity prices (30-day horizon)
2. ✅ Provide market trend insights for policymakers
3. ✅ Predict price volatility for buffer stock interventions
4. ✅ Improve decision-making for strategic market operations
5. ✅ Deliver real-time forecasts via interactive web app

---

## 🧠 Model Architecture

```
Input Layer  →  (60 days × N features)
                        │
        ┌───────────────▼───────────────┐
        │   BiLSTM (128 units)          │  ← captures past & future context
        │   BatchNormalization          │
        │   Dropout (0.3)               │
        └───────────────┬───────────────┘
                        │
        ┌───────────────▼───────────────┐
        │   LSTM (64 units)             │
        │   BatchNormalization          │
        │   Dropout (0.2)               │
        └───────────────┬───────────────┘
                        │
        ┌───────────────▼───────────────┐
        │   LSTM (32 units)             │
        │   BatchNormalization          │
        │   Dropout (0.2)               │
        └───────────────┬───────────────┘
                        │
        ┌───────────────▼───────────────┐
        │   Dense (64, ReLU)            │
        │   Dropout (0.1)               │
        └───────────────┬───────────────┘
                        │
        ┌───────────────▼───────────────┐
        │   Output: Dense (30, Linear)  │  ← 30-day price forecast
        └───────────────────────────────┘
```

### Key Design Choices

| Hyperparameter | Value | Why |
|----------------|-------|-----|
| **Loss Function** | Huber | Robust to price spike outliers (better than MSE) |
| **Optimizer** | Adam (lr=0.001) | Adaptive LR, fast convergence |
| **Lookback Window** | 60 days | Covers ~2 crop cycles & seasonal patterns |
| **Forecast Horizon** | 30 days | Actionable for buffer stock decisions |
| **Early Stopping** | Patience=15 | Prevents overfitting, restores best weights |
| **LR Scheduler** | ReduceLROnPlateau | Halves LR when val_loss plateaus |

---

## 📊 Dataset

**2,557 daily records (2018–2024) with 20+ features:**

```
agri_commodity_prices.csv
│
├── Price Columns (7)     → gram_price, tur_price, urad_price, moong_price,
│                           masur_price, onion_price, potato_price
│
├── Rolling Statistics    → 7-day MA, 30-day MA, 30-day std,
│                           7-day % change, 30-day % change
│
├── Agronomic Flags       → is_monsoon, is_festival_season,
│                           is_rabi, is_kharif
│
├── Policy Features       → gram_msp, tur_msp (Minimum Support Price)
│
├── External Factors      → rainfall_mm, fuel_price_index
│
└── Cyclical Time         → sin/cos of month, sin/cos of day_of_year
```

---

## 📈 Results

### Model Performance (Test Set)

| Commodity | MAE (₹) | RMSE (₹) | R² Score | MAPE % |
|-----------|---------|---------|---------|--------|
| **Gram** | ~₹106 | ~₹129 | 0.833 | 1.78% |
| **Tur** | ~₹129 | ~₹159 | 0.819 | 1.88% |
| **Urad** | ~₹115 | ~₹141 | 0.802 | 1.79% |
| **Moong** | ~₹140 | ~₹177 | 0.842 | 1.85% |
| **Masur** | ~₹97 | ~₹133 | 0.780 | 1.75% |
| **Onion** | ~₹217 | ~₹272 | 0.802 | 10.1% |
| **Potato** | ~₹103 | ~₹128 | 0.761 | 6.92% |

> **Note:** Higher MAPE for onion & potato is expected — their prices are extremely volatile due to seasonal demand-supply imbalances. This is normal, not a model flaw.

---

## 🚀 Deployment

The model is deployed as a **live Streamlit web app**:

🔗 **[Live App → your-username-agri-price-prediction.streamlit.app](https://share.streamlit.io)**

### How Input → Output Works

```
USER INPUT                          OUTPUT
──────────────────────────────────────────────────────
Select Commodity      →   Retrains model for that commodity
Adjust Lookback       →   Changes input sequence length
Adjust Forecast Days  →   Changes prediction horizon
Upload CSV            →   Uses your real price data
Toggle CI             →   Shows/hides ±5% confidence band
──────────────────────────────────────────────────────
KPI Cards             ←   Today's price, forecast, MAE, R², MAPE
Forecast Chart        ←   Historical + predicted + future line
Forecast Table        ←   Day-by-day prices with bounds
Download CSV          ←   Export forecast for reporting
Diagnostics           ←   Scatter plot + residuals
```

---

## 🛠 How to Run

### Option 1 — Google Colab (Recommended for Training)

```
1. Open colab.research.google.com
2. Upload: agri_price_prediction_COLAB.py + agri_commodity_prices.csv
3. Runtime → Change runtime type → T4 GPU
4. Run all 12 cells
```

### Option 2 — Streamlit App Locally

```bash
# Clone the repo
git clone https://github.com/your-username/agri-price-prediction.git
cd agri-price-prediction

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Option 3 — Deploy to Streamlit Cloud (Free)

```
1. Go to share.streamlit.io
2. Sign in with GitHub
3. New App → select this repo → main file: app.py
4. Click Deploy → live in 2 minutes ✅
```

---

## 📁 Project Structure

```
agri-price-prediction/
│
├── app.py                          ← Streamlit web app (deployment)
├── agri_price_prediction_COLAB.py  ← Full LSTM training pipeline (12 cells)
├── agri_commodity_prices.csv       ← Dataset (2,557 rows × 20 features)
├── requirements.txt                ← Python dependencies
├── README.md                       ← This file
│
└── plots/                          ← Auto-generated after training
    ├── eda_analysis.png
    ├── gram_result.png
    ├── onion_result.png
    ├── all_forecast.png
    └── metrics_summary.png
```

---

## 🔧 Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10+** | Core language |
| **TensorFlow / Keras** | LSTM model architecture & training |
| **scikit-learn** | MinMaxScaler, MAE, RMSE, R² metrics |
| **pandas / NumPy** | Data processing & feature engineering |
| **Matplotlib / Seaborn** | Visualization & diagnostic plots |
| **Streamlit** | Web app & interactive dashboard |
| **Google Colab** | Free GPU training (T4) |

---

## 💡 Why LSTM?

Commodity prices have **temporal dependencies** — today's price depends on the last 30–60 days of prices, seasonal crop cycles, rainfall, and policy events. LSTM is specifically designed to:

- **Remember** long-term patterns (e.g., annual onion price seasonality)
- **Forget** irrelevant old information
- **Handle** multivariate inputs (price + rainfall + MSP + fuel index)
- **Capture** non-linear relationships that ARIMA/SARIMA cannot

---

## 📝 Resume Bullet Points

```
• Built a Bidirectional LSTM deep learning model to forecast prices of 7 agri-
  horticultural commodities (pulses & vegetables) 30 days ahead, achieving
  MAPE < 2% for all pulse commodities — aligned with DoCA India's mandate.

• Engineered 20+ features: rolling statistics, cyclical time encodings, MSP
  policy data, rainfall indices on 2,500+ daily records spanning 2018–2024.

• Deployed live web app on Streamlit Cloud with interactive commodity
  selector, confidence intervals, and CSV forecast download.

• Tech: Python · TensorFlow · Streamlit · scikit-learn · pandas · matplotlib
```

---

## 👤 Author

Selvakiruthiga 
kiruthiga03.c@gmail.com

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
⭐ Star this repo if you found it useful!
</div>
