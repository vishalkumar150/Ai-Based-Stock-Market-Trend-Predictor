import streamlit as st
import pandas as pd
import numpy as np
import joblib
import yfinance as yf
import matplotlib.pyplot as plt

from indicators import add_indicators
from config import FEATURE_COLUMNS, MODEL_PATH, SCALER_PATH

# Load model + scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

st.set_page_config(page_title="AI Stock Predictor", layout="wide")

st.title("📈 AI-Based Stock Market Predictor")
st.write("Predict stock movement using Machine Learning + Technical Indicators.")

# Sidebar
st.sidebar.header("Select Stock")
symbol = st.sidebar.text_input("Enter stock symbol (AAPL, TSLA, MSFT...):", "AAPL")

if st.sidebar.button("Run Prediction"):
    
    with st.spinner("Fetching live data..."):
        data = yf.download(symbol, period="1y", interval="1d")

    if data.empty:
        st.error("Invalid stock symbol or API issue.")
        st.stop()

    data = add_indicators(data).dropna()

    # Latest row for prediction
    X = data.tail(1)[FEATURE_COLUMNS].fillna(0)
    Xs = scaler.transform(X)
    prob = model.predict_proba(Xs)[0]

    up, down = prob[1] * 100, prob[0] * 100
    
    # Live price
    live_price = data["Close"].iloc[-1]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(label=f"Current Price ({symbol})", value=f"${live_price:.2f}")

    with col2:
        if up > down:
            st.success(f"Prediction: 📈 UP ({up:.2f}%)")
        else:
            st.error(f"Prediction: 📉 DOWN ({down:.2f}%)")

    # Confidence Chart
    st.subheader("Prediction Confidence")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(["UP", "DOWN"], [up, down], color=["green", "red"])
    st.pyplot(fig)

    # Price chart
    st.subheader("Closing Price Chart")
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(data["Close"], color="black")
    st.pyplot(fig2)

    # RSI chart
    if "RSI_14" in data:
        st.subheader("RSI Chart")
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        ax3.plot(data["RSI_14"], color="purple")
        ax3.axhline(70, color="red", linestyle="--")
        ax3.axhline(30, color="green", linestyle="--")
        st.pyplot(fig3)

    # MACD chart
    if "MACD" in data:
        st.subheader("MACD & Signal")
        fig4, ax4 = plt.subplots(figsize=(10, 4))
        ax4.plot(data["MACD"], color="blue", label="MACD")
        ax4.plot(data["MACD_Signal"], color="orange", label="Signal")
        ax4.legend()
        st.pyplot(fig4)

    # Bollinger Bands
    if "BB_upper" in data:
        st.subheader("Bollinger Bands")
        fig5, ax5 = plt.subplots(figsize=(10, 4))
        ax5.plot(data["Close"], color="black", label="Close")
        ax5.plot(data["BB_upper"], color="red", label="Upper Band")
        ax5.plot(data["BB_lower"], color="green", label="Lower Band")
        ax5.legend()
        st.pyplot(fig5)

    # ADX
    if "ADX_14" in data:
        st.subheader("ADX - Trend Strength")
        fig6, ax6 = plt.subplots(figsize=(10, 4))
        ax6.plot(data["ADX_14"], color="brown")
        st.pyplot(fig6)

    # OBV
    if "OBV" in data:
        st.subheader("OBV - On Balance Volume")
        fig7, ax7 = plt.subplots(figsize=(10, 4))
        ax7.plot(data["OBV"], color="teal")
        st.pyplot(fig7)

    # 5-Day AI Forecast
    st.subheader("5-Day AI Forecast")

    results = []
    temp = data.copy()

    for day in range(1, 6):
        X = temp.tail(1)[FEATURE_COLUMNS]
        Xs = scaler.transform(X)
        prob = model.predict_proba(Xs)[0]

        up, down = prob[1] * 100, prob[0] * 100
        results.append((day, up, down))

        last_price = temp["Close"].iloc[-1]
        next_price = last_price * (1.003 if up > down else 0.997)

        row = temp.iloc[-1].copy()
        row["Close"] = next_price
        temp.loc[len(temp)] = row
        temp = add_indicators(temp).dropna()

    res_df = pd.DataFrame(results, columns=["Day", "UP %", "DOWN %"])
    st.table(res_df)
