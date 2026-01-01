# src/indicators.py
import pandas as pd
import numpy as np

def EMA(series, span):
    return series.ewm(span=span, adjust=False).mean()

def SMA(series, window):
    return series.rolling(window).mean()

def add_indicators(df):
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    # Moving Averages
    df["SMA_10"] = SMA(close, 10)
    df["SMA_20"] = SMA(close, 20)
    df["EMA_9"] = EMA(close, 9)
    df["EMA_20"] = EMA(close, 20)
    df["EMA_50"] = EMA(close, 50)

    # Returns + Volatility
    df["Return"] = close.pct_change()
    df["Volatility"] = df["Return"].rolling(10).std()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / (loss.replace(0, np.nan))
    df["RSI_14"] = 100 - (100 / (1 + rs))
    df["RSI_14"] = df["RSI_14"].fillna(50)

    # MACD
    ema12 = EMA(close, 12)
    ema26 = EMA(close, 26)
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = EMA(df["MACD"], 9)

    # Bollinger Bands
    ma20 = SMA(close, 20)
    std20 = close.rolling(20).std()
    df["BB_upper"] = ma20 + 2 * std20
    df["BB_lower"] = ma20 - 2 * std20
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / ma20.replace(0, np.nan)

    # Stochastic
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    df["Stoch_%K"] = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    df["Stoch_%D"] = df["Stoch_%K"].rolling(3).mean()

    # ADX
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    plus_dm = high.diff()
    minus_dm = low.diff() * -1

    plus_di = 100 * (plus_dm.rolling(14).sum() / tr.rolling(14).sum())
    minus_di = 100 * (minus_dm.rolling(14).sum() / tr.rolling(14).sum())

    dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di))
    df["ADX_14"] = dx.rolling(14).mean()

    # OBV
    obv = [0]
    for i in range(1, len(close)):
        if close.iat[i] > close.iat[i-1]:
            obv.append(obv[-1] + volume.iat[i])
        elif close.iat[i] < close.iat[i-1]:
            obv.append(obv[-1] - volume.iat[i])
        else:
            obv.append(obv[-1])
    df["OBV"] = obv

    return df.replace([np.inf, -np.inf], np.nan)
