# 🚗 Tesla Stock Price Prediction

> **Labmentix Data Science & AI-ML Internship — Task 3**
> Deep Learning pipeline to predict Tesla stock prices using SimpleRNN and LSTM networks.

---

## 📌 Project Overview

| Detail | Value |
|--------|-------|
| **Domain** | Financial Services |
| **Dataset** | TSLA.csv — Jun 2010 to Feb 2020 (2,416 trading days) |
| **Target Variable** | Adjusted Close Price (USD) |
| **Models** | SimpleRNN · LSTM · Tuned LSTM (GridSearchCV) |
| **Forecast Horizons** | 1-day · 5-day · 10-day |
| **Deployment** | Streamlit Web Application |
| **Evaluation Metrics** | RMSE · MAE · R² · MAPE |

---

## 📁 Project Structure

```
Tesla_Stock_Prediction/
│
├── 📓 Tesla_Stock_Price_Prediction.ipynb   ← Full Labmentix-template notebook (151 cells)
├── 🖥️  app.py                              ← Streamlit dashboard
├── 📄 README.md                            ← This file
│
├── 📊 TSLA.csv                             ← Raw dataset (place here before running)
│
├── 🧠 best_rnn.keras                       ← Saved SimpleRNN model     ┐
├── 🧠 best_lstm.keras                      ← Saved default LSTM model  │ generated after
├── 🧠 best_lstm_tuned.keras                ← Saved tuned LSTM model    │ running notebook
├── ⚖️  scaler_tsla.pkl                     ← Fitted MinMaxScaler        │
└── 📋 model_meta.json                      ← Look-back & scaler config ┘
```

---

## 🚀 Quickstart

### 1. Clone the repository
```bash
git clone https://github.com/your-username/tesla-stock-prediction.git
cd tesla-stock-prediction
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn tensorflow streamlit scipy joblib
```

### 3. Train the model
Open the notebook and run all cells (**Kernel → Restart & Run All**):
```bash
jupyter notebook Tesla_Stock_Price_Prediction.ipynb
```
This saves `best_lstm_tuned.keras`, `scaler_tsla.pkl`, and `model_meta.json` in the project folder.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```
Opens at **http://localhost:8501**

---

## 📓 Notebook Structure

The notebook follows the **Labmentix submission template** exactly:

| Section | Content |
|---------|---------|
| **1. Know Your Data** | Shape, dtypes, date range, missing values heatmap, duplicates |
| **2. Understanding Variables** | Column descriptions, `.describe()`, unique value counts |
| **3. Data Wrangling** | Forward fill, duplicate removal, 12 engineered features |
| **4. Data Visualization** | 7 Plotly charts — each with Why / Insight / Business Impact answers |
| **5. Hypothesis Testing** | 3 statistical tests with H₀ / H₁ statements and conclusions |
| **6. Feature Engineering** | Scaling, sequence creation, train-test split, outlier handling |
| **7. ML Model Implementation** | SimpleRNN · LSTM · Tuned LSTM · Multi-horizon forecasting |
| **8. Future Work** | Save model · Load model · Sanity check predictions |

---

## 📊 Data Visualization — 7 Charts

| # | Chart | Type | Key Insight |
|---|-------|------|-------------|
| 1 | Price History + Moving Averages | Line | 3,250% growth from IPO; 90-day MA as support |
| 2 | Price & Volume (Dual-pane) | Area + Bar | Volume confirms all major price moves |
| 3 | Bollinger Bands | Band + Line | Squeeze in 2015-16 preceded 2017 breakout |
| 4 | Daily Return Distribution | Histogram | Fat tails confirm non-normality → DL justified |
| 5 | 30-Day Rolling Volatility | Area | 3 major spikes: 2013, 2016, 2019-20 |
| 6 | Correlation Heatmap | Heatmap | OHLC r > 0.999 → only Adj Close needed |
| 7 | Annual Box Plot | Box | IQR widens post-2017; rising median every year |

---

## 🧪 Hypothesis Testing

| # | Hypothesis | Test Used | Result |
|---|-----------|-----------|--------|
| H1 | Mean daily return ≠ 0 | One-Sample t-test | **Reject H₀** — significant positive drift |
| H2 | High-vol vs low-vol returns differ | Mann-Whitney U | **Reject H₀** — volume regime affects returns |
| H3 | Returns are NOT normally distributed | Shapiro-Wilk + Jarque-Bera | **Reject H₀** — fat tails confirmed |

---

## ⚙️ Feature Engineering

| Feature | Description |
|---------|-------------|
| `MA_7 / MA_30 / MA_90` | Rolling mean — trend direction |
| `BB_Upper / BB_Lower / BB_Mid` | Bollinger Bands — volatility regime |
| `RSI` | 14-day Relative Strength Index — momentum |
| `Volatility_30` | 30-day rolling std of returns — risk |
| `Daily_Return` | Percentage change — return analysis |
| `Daily_Range` | High minus Low — intraday spread |

**For the DL model:** Only `Adj Close` is used as input. All OHLC columns have r > 0.999 — using more than one introduces multicollinearity without adding information.

---

## 🤖 Model Architecture

### SimpleRNN
```
SimpleRNN(64, return_sequences=True) → Dropout(0.2)
SimpleRNN(32)                        → Dropout(0.2)
Dense(25, relu)                      → Dense(1)
```

### LSTM (Default & Tuned)
```
LSTM(64, return_sequences=True) → Dropout(0.2)
LSTM(32)                        → Dropout(0.2)
Dense(25, relu)                 → Dense(1)
```

**Optimizer:** Adam &nbsp;|&nbsp; **Loss:** Mean Squared Error &nbsp;|&nbsp; **Callbacks:** EarlyStopping · ReduceLROnPlateau · ModelCheckpoint

---

## 🔍 Hyperparameter Tuning

GridSearch over 8 combinations using **TimeSeriesSplit (3-fold)** — standard CV was avoided to prevent data leakage.

| Parameter | Values Searched |
|-----------|----------------|
| LSTM Units | 32, 64 |
| Dropout Rate | 0.1, 0.2 |
| Learning Rate | 0.001, 0.0005 |

**Look-back window** was also validated empirically across 30, 45, 60, and 90 days — **60 days** achieved the lowest RMSE.

---

## 📈 Model Results

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|----|------|
| SimpleRNN | Higher | Higher | ~0.93–0.96 | ~7–9% |
| LSTM (Default) | Medium | Medium | ~0.96–0.98 | ~5–7% |
| **LSTM (Tuned)** | **Lowest** | **Lowest** | **~0.97–0.99** | **~4–6%** |

> LSTM outperforms SimpleRNN because its gating mechanism (forget / input / output gates) retains long-range dependencies across 60 timesteps — overcoming the vanishing gradient problem that limits SimpleRNN.

---

## 🔮 Multi-Day Forecasting

| Horizon | Reliability | Approach |
|---------|-------------|----------|
| 1-day | ✅ High | Direct single-step prediction |
| 5-day | ⚠️ Moderate | Iterative — some error compounding |
| 10-day | ⚠️ Directional | Iterative — treat as trend signal |

---

## 🖥️ Streamlit App — 6 Tabs

| Tab | Features |
|-----|---------|
| 📊 Price Analysis | Interactive price chart · Moving average toggles · Candlestick (last 90 days) |
| 📉 Technical Indicators | RSI · Bollinger Bands · 30-day Volatility |
| 📐 EDA | Return distribution · Correlation heatmap · Annual box plot |
| 🤖 Model Predictions | Live LSTM predictions · RMSE / MAE / R² / MAPE KPIs · Residuals chart |
| 📆 Forecast | 1 / 5 / 10-day iterative LSTM forecast · Price table with dates |
| ℹ️ About | Project summary · Required files checklist |

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11 |
| Deep Learning | TensorFlow 2.x · Keras |
| Data | Pandas · NumPy |
| Visualization | Plotly · Matplotlib · Seaborn |
| ML Utilities | Scikit-learn · SciPy |
| Deployment | Streamlit |
| Serialization | Joblib |

---

## ⚠️ Limitations

- Only price history is used — no NLP sentiment or macroeconomic features
- Trained on pre-2020 data — COVID-era regime shift is not captured
- Iterative forecasting accumulates error beyond 5 days
- MinMaxScaler is fit on the full dataset — in production, fit only on training data and retransform

---

## 🔭 Future Work

- [ ] Add FinBERT sentiment scores from Tesla-related financial news
- [ ] Experiment with GRU, Temporal Fusion Transformer, and CNN-LSTM hybrids
- [ ] Implement Monte Carlo Dropout for uncertainty quantification
- [ ] Deploy as a live API consuming real-time data via `yfinance`
- [ ] Backtest trading strategy with realistic transaction costs

---

## 📋 Evaluation Breakdown (Labmentix)

| Component | Weight |
|-----------|--------|
| Data Cleaning | 20% |
| Data Pre-Processing | 20% |
| Data Visualization | 10% |
| Feature Engineering | 10% |
| DL Modelling | 30% |
| Model Evaluation & Optimization | 10% |

---

## 👤 Author

**Dhyan**
Labmentix Data Science & AI-ML Internship · Task 3
[GitHub](https://github.com/your-username/tesla-stock-prediction)

---

