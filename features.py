import pandas as pd
import numpy as np
import ta


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    volume = data["Volume"]

    # Moving Averages
    for window in [5, 10, 20, 50, 200]:
        data[f"SMA_{window}"] = close.rolling(window).mean()
    for span in [5, 12, 26, 50]:
        data[f"EMA_{span}"] = close.ewm(span=span, adjust=False).mean()

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_hist"] = data["MACD"] - data["MACD_signal"]

    # RSI
    data["RSI_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    data["BB_upper"] = bb.bollinger_hband()
    data["BB_lower"] = bb.bollinger_lband()
    data["BB_mid"] = bb.bollinger_mavg()
    data["BB_width"] = (data["BB_upper"] - data["BB_lower"]) / data["BB_mid"]
    data["BB_pct"] = (close - data["BB_lower"]) / (data["BB_upper"] - data["BB_lower"])

    # ATR
    data["ATR_14"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    # Momentum
    for lag in [1, 5, 10, 20, 60]:
        data[f"Return_{lag}d"] = close.pct_change(lag)
        data[f"Mom_{lag}d"] = close - close.shift(lag)

    # Volatility
    for window in [5, 10, 20]:
        data[f"Volatility_{window}d"] = close.pct_change().rolling(window).std()

    # High-Low range
    data["HL_range"] = (high - low) / close

    # Volume indicators
    data["Volume_SMA_20"] = volume.rolling(20).mean()
    data["Volume_ratio"] = volume / data["Volume_SMA_20"]
    for lag in [1, 5]:
        data[f"Volume_change_{lag}d"] = volume.pct_change(lag)

    # On-Balance Volume
    data["OBV"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # Trend indicators
    data["Cross_SMA5_SMA20"] = (data["SMA_5"] > data["SMA_20"]).astype(int)
    data["Cross_SMA20_SMA50"] = (data["SMA_20"] > data["SMA_50"]).astype(int)
    data["Price_above_SMA50"] = (close > data["SMA_50"]).astype(int)
    data["Price_above_SMA200"] = (close > data["SMA_200"]).astype(int)

    # Seasonality
    data["DayOfWeek"] = data.index.dayofweek
    data["Month"] = data.index.month
    data["Quarter"] = data.index.quarter

    # Stochastic
    stoch = ta.momentum.StochasticOscillator(high, low, close, window=14)
    data["Stoch_k"] = stoch.stoch()
    data["Stoch_d"] = stoch.stoch_signal()

    # Williams %R
    data["Williams_R"] = ta.momentum.WilliamsRIndicator(high, low, close, lbp=14).williams_r()

    return data


SENTIMENT_COLS = ["Daily_Avg_Sentiment", "Daily_News_Volume"]

_EXCLUDE_COLS = frozenset([
    "Open", "High", "Low", "Close", "Volume",
    "Target", "Target_return", "Target_direction",
    "BB_upper", "BB_lower", "BB_mid",
    "SMA_5", "SMA_10", "SMA_20", "SMA_50", "SMA_200",
    "EMA_5", "EMA_12", "EMA_26", "EMA_50",
])


def build_feature_matrix(
    df: pd.DataFrame,
    target_col: str = "Close",
    horizon: int = 1,
    sentiment_df: pd.DataFrame | None = None,
):
    """Build the ML feature matrix.

    Parameters
    ----------
    df : price OHLCV DataFrame
    target_col : column to predict
    horizon : forecast horizon in trading days
    sentiment_df : optional DataFrame with index aligned to `df` and columns
                   Daily_Avg_Sentiment, Daily_News_Volume.
                   Must already be lagged/shifted for look-ahead prevention
                   (produced by sentiment.build_sentiment_features).
    """
    data = compute_technical_features(df)

    # ── Merge sentiment features ────────────────────────────────────────────
    if sentiment_df is not None and not sentiment_df.empty:
        # Align on the trading-day index; fill gaps with 0 (neutral)
        sent_aligned = sentiment_df.reindex(data.index).fillna(0.0)
        for col in SENTIMENT_COLS:
            if col in sent_aligned.columns:
                data[col] = sent_aligned[col].values
    else:
        # No sentiment available — fill with neutral values so feature
        # count stays constant and models don't crash.
        for col in SENTIMENT_COLS:
            data[col] = 0.0

    # Target: future price (horizon days ahead)
    data["Target"] = data[target_col].shift(-horizon)
    data["Target_return"] = (data["Target"] - data[target_col]) / data[target_col]
    data["Target_direction"] = (data["Target_return"] > 0).astype(int)

    feature_cols = [c for c in data.columns if c not in _EXCLUDE_COLS]

    # Replace inf/-inf with NaN, forward-fill, then clip to float32-safe range
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data[feature_cols] = data[feature_cols].ffill().bfill()
    data[feature_cols] = data[feature_cols].clip(-1e6, 1e6)

    data.dropna(inplace=True)
    return data, feature_cols
