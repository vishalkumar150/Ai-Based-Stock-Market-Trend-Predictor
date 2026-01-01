# src/preprocess.py
import pandas as pd
from indicators import add_indicators
from config import DATA_PATH, PROCESSED_PATH, TARGET_HORIZON

def preprocess():
    df = pd.read_csv(DATA_PATH)

    for col in ["Open","High","Low","Close","Adj Close","Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").dropna(subset=["Close"])

    df = add_indicators(df)
    df["Target"] = (df["Close"].shift(-TARGET_HORIZON) > df["Close"]).astype(int)
    df = df.dropna()

    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Preprocessed saved to {PROCESSED_PATH} — rows: {len(df)}")

if __name__ == "__main__":
    preprocess()
