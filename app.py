"""
Tesla Stock Price Prediction — Streamlit Dashboard
Labmentix Data Science Internship · Project 3
Run: streamlit run app.py
Requires: TSLA.csv, best_lstm_tuned.keras, scaler_tsla.pkl, model_meta.json
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os, json, warnings
warnings.filterwarnings("ignore")

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tesla Stock Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── STYLING ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    #root > div:first-child { padding-top: 0 !important; }
    .block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; }
    header[data-testid="stHeader"] { display: none !important; }
    .stApp { background-color: #0e1117; color: #fafafa; }

    /* Controls expander */
    .st-expander { background-color: #161b22 !important; border: 1px solid #30363d !important; border-radius: 10px !important; }
    .st-expander summary { color: #fafafa !important; font-weight: 600; }

    /* All inputs dark */
    input, [data-baseweb="input"] input {
        background-color: #21262d !important;
        color: #fafafa !important;
        -webkit-text-fill-color: #fafafa !important;
        border: 1px solid #30363d !important;
        border-radius: 6px !important;
    }
    [data-baseweb="select"] > div {
        background-color: #21262d !important;
        border: 1px solid #30363d !important;
    }
    [data-baseweb="select"] span {
        color: #fafafa !important;
        -webkit-text-fill-color: #fafafa !important;
    }
    [data-baseweb="popover"] [data-baseweb="menu"] { background-color: #21262d !important; }
    [data-baseweb="popover"] li { color: #fafafa !important; background-color: #21262d !important; }
    [data-baseweb="popover"] li:hover { background-color: #1f6feb !important; }

    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #1c2333, #21262d);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
        margin: 4px;
    }
    .kpi-title { font-size: 11px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 6px; }
    .kpi-value { font-size: 26px; font-weight: 700; color: #e6edf3; }
    .kpi-delta { font-size: 13px; margin-top: 4px; }
    .positive { color: #3fb950; }
    .negative { color: #f85149; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid #30363d; }
    .stTabs [data-baseweb="tab"] {
        background: #161b22; border-radius: 8px 8px 0 0;
        color: #8b949e; padding: 8px 18px; border: 1px solid #30363d;
    }
    .stTabs [aria-selected="true"] {
        background: #1f6feb !important;
        color: white !important;
        border-color: #1f6feb !important;
    }

    /* Checkbox label */
    label[data-baseweb="checkbox"] span { color: #fafafa !important; }
</style>
""", unsafe_allow_html=True)

DARK_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#161b22",
    font_color="#fafafa"
)

# ── HELPERS ───────────────────────────────────────────────────────────────────
def kpi(col, title, value, delta=None, delta_pct=False):
    d_html = ""
    if delta is not None:
        cls  = "positive" if delta >= 0 else "negative"
        sign = "▲" if delta >= 0 else "▼"
        sfx  = "%" if delta_pct else ""
        d_html = f'<div class="kpi-delta {cls}">{sign} {abs(delta):.2f}{sfx}</div>'
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        {d_html}
    </div>""", unsafe_allow_html=True)

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("C:\\Users\\Dell\\Desktop\\INTERNSHIPS\\Labmentix(DS_AI_ML)\\Mini Project\\3\\Dataset\\TSLA.csv", parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.ffill(inplace=True)
    df['Daily_Return']  = df['Adj Close'].pct_change() * 100
    df['MA_7']          = df['Adj Close'].rolling(7).mean()
    df['MA_30']         = df['Adj Close'].rolling(30).mean()
    df['MA_90']         = df['Adj Close'].rolling(90).mean()
    df['BB_Mid']        = df['Adj Close'].rolling(20).mean()
    df['BB_Std']        = df['Adj Close'].rolling(20).std()
    df['BB_Upper']      = df['BB_Mid'] + 2 * df['BB_Std']
    df['BB_Lower']      = df['BB_Mid'] - 2 * df['BB_Std']
    delta               = df['Adj Close'].diff()
    gain                = delta.clip(lower=0).rolling(14).mean()
    loss                = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI']           = 100 - (100 / (1 + gain / loss))
    df['Volatility_30'] = df['Daily_Return'].rolling(30).std()
    df['Daily_Range']   = df['High'] - df['Low']
    df['Year']          = df['Date'].dt.year
    df['Month']         = df['Date'].dt.month
    return df

df = load_data()

# ── MODEL LOADING ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_assets():
    import tensorflow as tf
    import joblib

    model, scaler_obj, meta = None, None, {}

    # Load metadata
    if os.path.exists("model_meta.json"):
        with open("model_meta.json") as f:
            meta = json.load(f)

    # Load scaler
    if os.path.exists("scaler_tsla.pkl"):
        scaler_obj = joblib.load("scaler_tsla.pkl")

    # Load Keras model — try multiple strategies for version compatibility
    if os.path.exists("best_lstm_tuned.keras"):
        try:
            # Strategy 1: standard load
            model = tf.keras.models.load_model("best_lstm_tuned.keras")
        except Exception:
            try:
                # Strategy 2: safe_mode=False (fixes quantization_config issue)
                model = tf.keras.models.load_model(
                    "best_lstm_tuned.keras", safe_mode=False
                )
            except Exception:
                try:
                    # Strategy 3: rebuild architecture and load weights only
                    from tensorflow.keras.models import Sequential
                    from tensorflow.keras.layers import LSTM, Dense, Dropout
                    look_back = meta.get("look_back", 60)
                    units     = meta.get("units", 64)
                    dropout   = meta.get("dropout", 0.1)
                    m = Sequential([
                        LSTM(units, return_sequences=True, input_shape=(look_back, 1)),
                        Dropout(dropout),
                        LSTM(units // 2, return_sequences=False),
                        Dropout(dropout),
                        Dense(25, activation="relu"),
                        Dense(1)
                    ])
                    m.compile(optimizer="adam", loss="mse", metrics=["mae"])
                    m.load_weights("best_lstm_tuned.keras")
                    model = m
                except Exception as e:
                    st.error(f"Could not load model: {e}")
                    model = None

    return model, scaler_obj, meta

model, scaler_loaded, meta = load_model_assets()
LOOK_BACK  = meta.get("look_back", 60)
model_ready = model is not None and scaler_loaded is not None

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("# 🚗 Tesla Stock Price Prediction")
st.markdown("**Deep Learning · SimpleRNN + LSTM · Labmentix Data Science Internship — Task 3**")
st.markdown("---")

# ── CONTROLS (inline — no sidebar) ───────────────────────────────────────────
with st.expander("⚙️  Controls — Date Range · Chart Options · Forecast Horizon", expanded=True):
    cc1, cc2, cc3, cc4, cc5, cc6 = st.columns([2, 2, 1.3, 1.3, 1.3, 2])
    with cc1:
        min_date   = df['Date'].min().date()
        max_date   = df['Date'].max().date()
        start_date = st.date_input("📅 From", value=pd.Timestamp("2017-01-01").date(),
                                   min_value=min_date, max_value=max_date)
    with cc2:
        end_date = st.date_input("📅 To", value=max_date,
                                 min_value=min_date, max_value=max_date)
    with cc3:
        show_ma  = st.checkbox("Moving Avg", value=True)
    with cc4:
        show_bb  = st.checkbox("Bollinger", value=False)
    with cc5:
        show_vol = st.checkbox("Volume", value=True)
    with cc6:
        forecast_days = st.selectbox("🔮 Forecast Horizon", [1, 5, 10])

    if model_ready:
        st.success("🧠  LSTM model loaded and ready for predictions", icon="✅")
    else:
        st.error("⚠️  Model not found — run the notebook first to generate best_lstm_tuned.keras", icon="⚠️")

# ── FILTER DATA ───────────────────────────────────────────────────────────────
mask = (df['Date'].dt.date >= start_date) & (df['Date'].dt.date <= end_date)
dff  = df[mask].copy()

# ── KPI ROW ───────────────────────────────────────────────────────────────────
latest  = dff.iloc[-1] if len(dff) > 1 else df.iloc[-1]
prev    = dff.iloc[-2] if len(dff) > 1 else df.iloc[-2]
pct_chg = ((latest['Adj Close'] - prev['Adj Close']) / prev['Adj Close']) * 100

c1, c2, c3, c4, c5 = st.columns(5)
kpi(c1, "Adj Close", f"${latest['Adj Close']:.2f}", delta=pct_chg, delta_pct=True)
kpi(c2, "Open",      f"${latest['Open']:.2f}")
kpi(c3, "High",      f"${latest['High']:.2f}")
kpi(c4, "Low",       f"${latest['Low']:.2f}")
kpi(c5, "Volume",    f"{latest['Volume']/1e6:.1f}M")
st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(["📊 Price Analysis", "📉 Technical Indicators",
                "📐 EDA", "🤖 Model Predictions", "📆 Forecast", "ℹ️ About"])

# ─── TAB 1: PRICE ANALYSIS ───────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Price History")
    n_rows  = 2 if show_vol else 1
    heights = [0.73, 0.27] if show_vol else [1.0]
    titles  = ("Adjusted Close Price", "Volume") if show_vol else ("Adjusted Close Price",)
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True,
                        row_heights=heights, subplot_titles=titles)

    fig.add_trace(go.Scatter(x=dff['Date'], y=dff['Adj Close'], name='Adj Close',
                  line=dict(color='#58a6ff', width=2)), row=1, col=1)
    if show_ma:
        fig.add_trace(go.Scatter(x=dff['Date'], y=dff['MA_7'],  name='MA 7',
                      line=dict(color='#ff7043', width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=dff['Date'], y=dff['MA_30'], name='MA 30',
                      line=dict(color='#66bb6a', width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=dff['Date'], y=dff['MA_90'], name='MA 90',
                      line=dict(color='#ffd54f', width=1.2)), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=dff['Date'], y=dff['BB_Upper'], name='BB Upper',
                      line=dict(color='rgba(248,81,73,0.5)', dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=dff['Date'], y=dff['BB_Lower'], name='BB Lower',
                      line=dict(color='rgba(63,185,80,0.5)', dash='dash'),
                      fill='tonexty', fillcolor='rgba(88,166,255,0.05)'), row=1, col=1)
    if show_vol:
        colors = ['#3fb950' if r >= 0 else '#f85149' for r in dff['Daily_Return'].fillna(0)]
        fig.add_trace(go.Bar(x=dff['Date'], y=dff['Volume'],
                      marker_color=colors, showlegend=False), row=2, col=1)

    fig.update_layout(**DARK_LAYOUT, height=480, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Candlestick — Last 90 Trading Days")
    candle = dff.tail(90)
    fig2 = go.Figure(go.Candlestick(
        x=candle['Date'], open=candle['Open'], high=candle['High'],
        low=candle['Low'],   close=candle['Close'],
        increasing_line_color='#3fb950', decreasing_line_color='#f85149'))
    fig2.update_layout(**DARK_LAYOUT, height=360, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig2, use_container_width=True)

# ─── TAB 2: TECHNICAL INDICATORS ─────────────────────────────────────────────
with tabs[1]:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("RSI (14-day)")
        fig_rsi = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4])
        fig_rsi.add_trace(go.Scatter(x=dff['Date'], y=dff['Adj Close'],
                          line=dict(color='#58a6ff')), row=1, col=1)
        fig_rsi.add_trace(go.Scatter(x=dff['Date'], y=dff['RSI'],
                          line=dict(color='#ff7043')), row=2, col=1)
        fig_rsi.add_hline(y=70, line=dict(color='#f85149', dash='dash'), row=2, col=1)
        fig_rsi.add_hline(y=30, line=dict(color='#3fb950', dash='dash'), row=2, col=1)
        fig_rsi.add_hrect(y0=70, y1=100, fillcolor='rgba(248,81,73,0.07)', line_width=0, row=2, col=1)
        fig_rsi.add_hrect(y0=0,  y1=30,  fillcolor='rgba(63,185,80,0.07)', line_width=0, row=2, col=1)
        fig_rsi.update_layout(**DARK_LAYOUT, height=420, showlegend=False)
        st.plotly_chart(fig_rsi, use_container_width=True)

    with col_r:
        st.subheader("Bollinger Bands (20-day)")
        fig_bb = go.Figure()
        fig_bb.add_trace(go.Scatter(x=dff['Date'], y=dff['BB_Upper'], name='Upper',
                         line=dict(color='rgba(248,81,73,0.55)', dash='dash')))
        fig_bb.add_trace(go.Scatter(x=dff['Date'], y=dff['BB_Lower'], name='Lower',
                         line=dict(color='rgba(63,185,80,0.55)', dash='dash'),
                         fill='tonexty', fillcolor='rgba(88,166,255,0.06)'))
        fig_bb.add_trace(go.Scatter(x=dff['Date'], y=dff['Adj Close'], name='Price',
                         line=dict(color='#58a6ff', width=1.8)))
        fig_bb.add_trace(go.Scatter(x=dff['Date'], y=dff['BB_Mid'], name='MA 20',
                         line=dict(color='#ffd54f', width=1)))
        fig_bb.update_layout(**DARK_LAYOUT, height=420)
        st.plotly_chart(fig_bb, use_container_width=True)

    st.subheader("30-Day Rolling Volatility")
    vc = dff.dropna(subset=['Volatility_30'])
    fig_vol = go.Figure(go.Scatter(x=vc['Date'], y=vc['Volatility_30'],
                        fill='tozeroy', fillcolor='rgba(255,112,67,0.15)',
                        line=dict(color='#ff7043', width=1.8)))
    fig_vol.update_layout(**DARK_LAYOUT, height=300,
                          xaxis_title='Date', yaxis_title='Volatility (%)')
    st.plotly_chart(fig_vol, use_container_width=True)

# ─── TAB 3: EDA ──────────────────────────────────────────────────────────────
with tabs[2]:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Daily Return Distribution")
        ret = dff['Daily_Return'].dropna()
        fig_ret = px.histogram(ret, nbins=80, template="plotly_dark",
                               color_discrete_sequence=['#58a6ff'],
                               labels={'value': 'Daily Return (%)'})
        fig_ret.add_vline(x=0, line_color='#f85149', line_dash='dash')
        fig_ret.update_layout(height=340, showlegend=False,
                              paper_bgcolor="#0e1117", plot_bgcolor="#161b22")
        st.plotly_chart(fig_ret, use_container_width=True)
        st.markdown(f"**Mean:** {ret.mean():.3f}% &nbsp;|&nbsp; **Std:** {ret.std():.3f}% &nbsp;|&nbsp; **Skew:** {ret.skew():.3f} &nbsp;|&nbsp; **Kurt:** {ret.kurtosis():.3f}")

    with col_b:
        st.subheader("Correlation Heatmap")
        cols_corr = ['Open','High','Low','Close','Adj Close','Daily_Return','MA_30','RSI','Volatility_30']
        corr = dff[cols_corr].corr().round(2)
        fig_corr = px.imshow(corr, text_auto=True, template="plotly_dark",
                             color_continuous_scale='RdBu_r', aspect='auto')
        fig_corr.update_layout(height=380, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Annual Price Distribution (Box Plot)")
    fig_box = px.box(df, x='Year', y='Adj Close', template="plotly_dark",
                     color='Year', labels={'Adj Close': 'Price (USD)'})
    fig_box.update_layout(height=380, showlegend=False,
                          paper_bgcolor="#0e1117", plot_bgcolor="#161b22")
    st.plotly_chart(fig_box, use_container_width=True)

# ─── TAB 4: MODEL PREDICTIONS ────────────────────────────────────────────────
with tabs[3]:
    st.subheader("🤖 LSTM Model — Test Set Predictions")
    if not model_ready:
        st.error("**Model files not found.** Run the notebook first to generate `best_lstm_tuned.keras`, `scaler_tsla.pkl`, and `model_meta.json`, then restart the app.")
    else:
        price_arr   = df['Adj Close'].values.reshape(-1, 1)
        scaled_full = scaler_loaded.transform(price_arr)

        def create_sequences(data, look_back):
            X, y = [], []
            for i in range(look_back, len(data)):
                X.append(data[i - look_back:i, 0])
                y.append(data[i, 0])
            return np.array(X), np.array(y)

        X_all, y_all = create_sequences(scaled_full, LOOK_BACK)
        X_all = X_all.reshape(X_all.shape[0], LOOK_BACK, 1)
        split      = int(len(X_all) * 0.80)
        X_test_app = X_all[split:]
        y_test_app = y_all[split:]
        test_dates = df['Date'].iloc[LOOK_BACK + split:].values

        with st.spinner("Running predictions..."):
            preds_scaled = model.predict(X_test_app, verbose=0)
            preds  = scaler_loaded.inverse_transform(preds_scaled)
            actual = scaler_loaded.inverse_transform(y_test_app.reshape(-1, 1))

        rmse = np.sqrt(mean_squared_error(actual, preds))
        mae  = mean_absolute_error(actual, preds)
        r2   = r2_score(actual, preds)
        mape = np.mean(np.abs((actual - preds) / actual)) * 100

        m1, m2, m3, m4 = st.columns(4)
        kpi(m1, "RMSE",     f"${rmse:.2f}")
        kpi(m2, "MAE",      f"${mae:.2f}")
        kpi(m3, "R² Score", f"{r2:.4f}")
        kpi(m4, "MAPE",     f"{mape:.2f}%")
        st.markdown("<br>", unsafe_allow_html=True)

        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=test_dates[:len(actual)], y=actual.flatten(),
                           name='Actual', line=dict(color='#58a6ff', width=2)))
        fig_pred.add_trace(go.Scatter(x=test_dates[:len(preds)], y=preds.flatten(),
                           name='LSTM Predicted', line=dict(color='#ffd54f', width=1.8, dash='dash')))
        fig_pred.update_layout(title='LSTM Tuned — Actual vs Predicted (Test Set)',
                               **DARK_LAYOUT, height=430, hovermode='x unified',
                               xaxis_title='Date', yaxis_title='Price (USD)')
        st.plotly_chart(fig_pred, use_container_width=True)

        residuals = actual.flatten() - preds.flatten()
        fig_res = go.Figure(go.Scatter(x=test_dates[:len(residuals)], y=residuals,
                            mode='lines', line=dict(color='#ff7043', width=1),
                            fill='tozeroy', fillcolor='rgba(255,112,67,0.1)'))
        fig_res.add_hline(y=0, line_color='#8b949e', line_dash='dash')
        fig_res.update_layout(title='Prediction Residuals (Actual − Predicted)',
                              **DARK_LAYOUT, height=280,
                              xaxis_title='Date', yaxis_title='Residual ($)')
        st.plotly_chart(fig_res, use_container_width=True)

# ─── TAB 5: FORECAST ─────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader(f"📆 {forecast_days}-Day Ahead Price Forecast")
    if not model_ready:
        st.error("Train the notebook first to enable LSTM forecasting.")
    else:
        scaled_fc  = scaler_loaded.transform(df['Adj Close'].values.reshape(-1, 1))
        last_date  = df['Date'].max()
        last_price = df['Adj Close'].iloc[-1]

        def forecast_n(mdl, data_scaled, scaler, look_back, n):
            seq = data_scaled[-look_back:].flatten().tolist()
            out = []
            for _ in range(n):
                x = np.array(seq[-look_back:]).reshape(1, look_back, 1)
                p = mdl.predict(x, verbose=0)[0, 0]
                out.append(p)
                seq.append(p)
            return scaler.inverse_transform(np.array(out).reshape(-1, 1)).flatten()

        with st.spinner(f"Forecasting {forecast_days} day(s)..."):
            fc_prices    = forecast_n(model, scaled_fc, scaler_loaded, LOOK_BACK, forecast_days)
        future_dates = [last_date + pd.Timedelta(days=i + 1) for i in range(forecast_days)]

        hist_90 = df.tail(90)
        fig_fc  = go.Figure()
        fig_fc.add_trace(go.Scatter(x=hist_90['Date'], y=hist_90['Adj Close'],
                         name='Historical (90d)', line=dict(color='#58a6ff', width=2)))
        fig_fc.add_trace(go.Scatter(x=future_dates, y=fc_prices,
                         name=f'{forecast_days}-Day Forecast',
                         line=dict(color='#ffd54f', width=2.2, dash='dash'),
                         mode='lines+markers',
                         marker=dict(size=10, symbol='diamond', color='#ffd54f')))
        fig_fc.add_vline(x=last_date, line=dict(color='#8b949e', dash='dot'), line_width=1)
        fig_fc.update_layout(title=f'LSTM — {forecast_days}-Day Forecast from {last_date.date()}',
                             **DARK_LAYOUT, height=430, hovermode='x unified',
                             xaxis_title='Date', yaxis_title='Price (USD)')
        st.plotly_chart(fig_fc, use_container_width=True)

        fc_df = pd.DataFrame({
            'Day':                  [f"Day +{i+1}" for i in range(forecast_days)],
            'Date':                 [d.date() for d in future_dates],
            'Forecast Price ($)':   [round(p, 2) for p in fc_prices],
            'Change from Last ($)': [round(p - last_price, 2) for p in fc_prices],
            'Change (%)':           [round((p - last_price) / last_price * 100, 2) for p in fc_prices]
        })
        st.dataframe(fc_df, use_container_width=True, hide_index=True)

        if forecast_days == 1:
            st.success("✅ 1-day forecast — highest reliability.")
        elif forecast_days == 5:
            st.warning("⚠️ 5-day forecast — moderate reliability, some error compounding.")
        else:
            st.warning("⚠️ 10-day forecast — directional signal only.")

# ─── TAB 6: ABOUT ────────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("ℹ️ Project Overview")
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.markdown("""
### 🚗 Tesla Stock Price Prediction
**Labmentix Data Science Internship — Task 3**

| Detail | Value |
|--------|-------|
| Dataset | TSLA.csv — Jun 2010 → Feb 2020 (2,416 rows) |
| Target | Adjusted Close Price |
| Models | SimpleRNN · LSTM · Tuned LSTM (GridSearchCV) |
| Look-back | 60 trading days |
| Train/Test | 80% / 20% temporal split |
| Forecast | 1-day, 5-day, 10-day iterative prediction |
| Metrics | RMSE · MAE · R² · MAPE |

#### Technical Stack
`Python 3.11` · `TensorFlow / Keras` · `Scikit-learn` · `Pandas` · `NumPy` · `Plotly` · `Streamlit`

#### Evaluation Weights (Labmentix)
| Component | Weight |
|-----------|--------|
| Data Cleaning | 20% |
| Pre-Processing | 20% |
| Visualization | 10% |
| Feature Engineering | 10% |
| DL Modelling | 30% |
| Model Evaluation & Optimization | 10% |
        """)
    with col_r:
        st.markdown("### 📁 Required Files")
        st.code("""
📦 Project Folder/
├── TSLA.csv
├── app.py
├── best_lstm_tuned.keras
├── scaler_tsla.pkl
├── model_meta.json
└── Tesla_Stock_Price_Prediction.ipynb
        """)
        st.markdown("### ▶️ Run the App")
        st.code("streamlit run app.py", language="bash")