# src/predict.py
"""
Simplified model – ONLY:
✔ CSV Prediction
✔ Real-time Prediction (Finnhub)
❌ NO Candlesticks
❌ NO Auto-refresh Loop
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from colorama import Fore, Style
import yfinance as yf

from config import DATA_PATH, MODEL_PATH, SCALER_PATH, FEATURE_COLUMNS
from indicators import add_indicators


# ==============================
# FINNHUB REAL-TIME QUOTE (optional)
# ==============================
try:
    from finnhub_api import API_KEY
    import finnhub
    finnhub_client = finnhub.Client(api_key=API_KEY)
except:
    finnhub_client = None


def get_realtime_price(symbol):
    """LIVE price via Finnhub quote / Not candles."""
    if finnhub_client is None:
        return None

    try:
        q = finnhub_client.quote(symbol)
        return {
            "current": q.get("c"),
            "open": q.get("o"),
            "high": q.get("h"),
            "low": q.get("l"),
            "prev_close": q.get("pc"),
        }
    except:
        return None


# ==============================
# CHARTING HELPERS
# ==============================
def plot_confidence(up, down):
    plt.figure(figsize=(4, 3))
    plt.bar(["UP", "DOWN"], [up, down], color=["green", "red"])
    plt.title("Prediction Confidence (%)")
    plt.show()


def plot_price(df):
    plt.figure(figsize=(8, 4))
    plt.plot(df["Close"], color="black")
    plt.title("Close Price")
    plt.grid(True)
    plt.show()


def plot_rsi(df):
    if "RSI_14" not in df:
        return
    plt.figure(figsize=(8, 3))
    plt.plot(df["RSI_14"], color="purple")
    plt.axhline(70, color="red", linestyle="--")
    plt.axhline(30, color="green", linestyle="--")
    plt.title("RSI 14")
    plt.grid(True)
    plt.show()


def plot_macd(df):
    if "MACD" not in df:
        return
    plt.figure(figsize=(8, 3))
    plt.plot(df["MACD"], color="blue")
    plt.plot(df["MACD_Signal"], color="orange")
    plt.title("MACD")
    plt.grid(True)
    plt.show()


def plot_bollinger(df):
    if "BB_upper" not in df:
        return
    plt.figure(figsize=(8, 4))
    plt.plot(df["Close"], color="black")
    plt.plot(df["BB_upper"], color="red")
    plt.plot(df["BB_lower"], color="green")
    plt.title("Bollinger Bands")
    plt.grid(True)
    plt.show()


def plot_adx(df):
    if "ADX_14" not in df:
        return
    plt.figure(figsize=(8, 3))
    plt.plot(df["ADX_14"], color="brown")
    plt.title("ADX 14")
    plt.grid(True)
    plt.show()


def plot_obv(df):
    if "OBV" not in df:
        return
    plt.figure(figsize=(8, 3))
    plt.plot(df["OBV"], color="teal")
    plt.title("OBV")
    plt.grid(True)
    plt.show()


# ==============================
# FORECASTING ENGINE
# ==============================
def forecast_5_days(df, model, scaler):
    tmp = df.copy()
    results = []

    for day in range(1, 6):
        X = tmp.tail(1)[FEATURE_COLUMNS].fillna(0)
        Xs = scaler.transform(X)
        prob = model.predict_proba(Xs)[0]

        up, down = prob[1] * 100, prob[0] * 100
        results.append((day, up, down))

        last_close = tmp["Close"].iloc[-1]
        next_close = last_close * (1.003 if up > down else 0.997)

        row = tmp.iloc[-1].copy()
        row["Close"] = next_close
        tmp.loc[len(tmp)] = row
        tmp = add_indicators(tmp).dropna()

    return results


def plot_forecast(results):
    days = [x[0] for x in results]
    ups = [x[1] for x in results]
    downs = [x[2] for x in results]

    plt.figure(figsize=(6, 3))
    plt.plot(days, ups, "-o", color="green", label="UP %")
    plt.plot(days, downs, "-o", color="red", label="DOWN %")
    plt.legend()
    plt.title("5-Day Forecast")
    plt.grid(True)
    plt.show()


# ==============================
# CSV Prediction
# ==============================
def run_csv_prediction():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    df = pd.read_csv(DATA_PATH)
    df = add_indicators(df).dropna()

    X = df.tail(1)[FEATURE_COLUMNS]
    Xs = scaler.transform(X)

    prob = model.predict_proba(Xs)[0]
    up, down = prob[1] * 100, prob[0] * 100

    print("\n--- CSV PREDICTION ---")
    if up > down:
        print(Fore.GREEN + f"UP 📈 ({up:.2f}%)" + Style.RESET_ALL)
    else:
        print(Fore.RED + f"DOWN 📉 ({down:.2f}%)" + Style.RESET_ALL)

    plot_confidence(up, down)
    plot_price(df)
    plot_rsi(df)
    plot_macd(df)
    plot_bollinger(df)
    plot_adx(df)
    plot_obv(df)

    results = forecast_5_days(df, model, scaler)
    plot_forecast(results)


# ==============================
# Real-time Prediction using Finnhub
# ==============================
def predict_with_realtime(symbol):
    live = get_realtime_price(symbol)

    if not live or not live["current"]:
        print("Real-time quote not available.")
        return

    print(f"\nLive Price: {live['current']}")

    df = pd.DataFrame([{
        "Open": live["open"],
        "High": live["high"],
        "Low": live["low"],
        "Close": live["current"],
        "Adj Close": live["current"],
        "Volume": 1000000
    }])

    df = add_indicators(df).fillna(0)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    Xs = scaler.transform(df[FEATURE_COLUMNS])
    prob = model.predict_proba(Xs)[0]

    up, down = prob[1] * 100, prob[0] * 100

    print("\n--- REAL-TIME PREDICTION ---")
    if up > down:
        print(Fore.GREEN + f"UP 📈 ({up:.2f}%)" + Style.RESET_ALL)
    else:
        print(Fore.RED + f"DOWN 📉 ({down:.2f}%)" + Style.RESET_ALL)

    plot_confidence(up, down)


# ==============================
# MENU (ONLY 3 OPTIONS)
# ==============================
def main_menu():
    print("""
Select Mode:
1 → CSV Prediction
2 → Real-time Prediction (Finnhub quote)
3 → Exit
""")

    ch = input("Enter choice: ")

    if ch == "1":
        run_csv_prediction()

    elif ch == "2":
        symbol = input("Symbol (AAPL, TSLA, etc): ")
        predict_with_realtime(symbol)

    else:
        print("Exit.")


if __name__ == "__main__":
    main_menu()
