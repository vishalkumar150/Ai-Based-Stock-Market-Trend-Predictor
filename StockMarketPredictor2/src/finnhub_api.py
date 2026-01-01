# src/finnhub_api.py
import finnhub

# ================================
#  SET YOUR API KEY HERE
# ================================
API_KEY = "d4har11r01qgvvc6rg7gd4har11r01qgvvc6rg80"  # <-- paste your Finnhub API key

# Initialize client
finnhub_client = finnhub.Client(api_key=API_KEY)


def get_realtime_price(symbol: str):
    """
    Returns real-time price for NSE/NYSE/NASDAQ using Finnhub.
    Example tickers:
        RELIANCE.NS
        TCS.NS
        AAPL
        TSLA
    """
    try:
        data = finnhub_client.quote(symbol)
        return {
            "current": data['c'],
            "open": data['o'],
            "high": data['h'],
            "low": data['l'],
            "prev_close": data['pc']
        }
    except Exception as e:
        print("Error fetching price:", e)
        return None


def get_realtime_candle(symbol: str, resolution="1"):
    """
    Fetches real-time candle/ohlc data.
    resolution:
        1 = 1 minute
        5 = 5 minutes
        15 = 15 minutes
        D = daily
    """
    import time
    current_time = int(time.time())

    try:
        data = finnhub_client.stock_candles(
            symbol,
            resolution,
            current_time - 3600*2,  # last 2 hours
            current_time
        )
        return data
    except Exception as e:
        print("Error fetching candle:", e)
        return None
