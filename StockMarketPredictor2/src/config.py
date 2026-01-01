# src/config.py

DATA_PATH = "data/stock.csv"
PROCESSED_PATH = "data/processed.csv"

MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

TARGET_HORIZON = 1

FEATURE_COLUMNS = [
    "SMA_10","SMA_20","EMA_9","EMA_20","EMA_50",
    "Return","Volatility",
    "RSI_14",
    "MACD","MACD_Signal",
    "BB_upper","BB_lower","BB_width",
    "Stoch_%K","Stoch_%D",
    "ADX_14",
    "OBV"
]
