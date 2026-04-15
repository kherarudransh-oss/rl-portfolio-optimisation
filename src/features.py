"""
Feature engineering: technical indicators computed from price data.
All features are computed per-asset and stacked into the observation space.
"""

import numpy as np
import pandas as pd
from typing import Dict, List


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi / 100.0  # Normalize to [0, 1]


def compute_macd(
    prices: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple:
    """MACD line and signal line, normalized by price."""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = (ema_fast - ema_slow) / prices
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def compute_bollinger_width(prices: pd.Series, period: int = 20) -> pd.Series:
    """Bollinger Band width as fraction of middle band."""
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    width = (2 * std) / (sma + 1e-10)
    return width


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range, normalized by close price."""
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean() / (close + 1e-10)
    return atr


def compute_sma_cross(prices: pd.Series, fast: int = 20, slow: int = 50) -> pd.Series:
    """Binary signal: 1 if fast SMA > slow SMA, else 0."""
    sma_fast = prices.rolling(window=fast).mean()
    sma_slow = prices.rolling(window=slow).mean()
    return (sma_fast > sma_slow).astype(float)


def compute_volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume relative to its moving average."""
    avg_vol = volume.rolling(window=period).mean()
    ratio = volume / (avg_vol + 1e-10)
    return ratio.clip(0, 5)  # Cap at 5x to avoid extreme outliers


def compute_drawdown(prices: pd.Series) -> pd.Series:
    """Current drawdown from running peak (negative values)."""
    peak = prices.expanding().max()
    dd = (prices - peak) / (peak + 1e-10)
    return dd


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns."""
    return np.log(prices / prices.shift(1))


def build_features_for_asset(
    prices: pd.Series,
    volumes: pd.Series = None,
    highs: pd.Series = None,
    lows: pd.Series = None,
) -> pd.DataFrame:
    """
    Compute all technical features for a single asset.
    Returns DataFrame with one column per feature.
    """
    features = {}

    features["log_return"] = compute_log_returns(prices)
    features["rsi_14"] = compute_rsi(prices, 14)

    macd_line, macd_signal = compute_macd(prices)
    features["macd"] = macd_line
    features["macd_signal"] = macd_signal

    features["bb_width_20"] = compute_bollinger_width(prices, 20)
    features["sma_cross_20_50"] = compute_sma_cross(prices, 20, 50)
    features["drawdown"] = compute_drawdown(prices)

    if highs is not None and lows is not None:
        features["atr_14"] = compute_atr(highs, lows, prices, 14)

    if volumes is not None:
        features["volume_ratio_20"] = compute_volume_ratio(volumes, 20)

    df = pd.DataFrame(features, index=prices.index)
    return df


def build_feature_matrix(
    prices: pd.DataFrame,
    lookback: int = 30,
) -> Dict[str, np.ndarray]:
    """
    Build the full feature matrix for all assets.

    Returns:
        features_dict with:
            'features': np.ndarray of shape (T, n_assets, n_features)
            'returns': np.ndarray of shape (T, n_assets)
            'prices': np.ndarray of shape (T, n_assets)
            'dates': pd.DatetimeIndex
            'feature_names': list of feature name strings
            'asset_names': list of ticker strings
    """
    all_features = []
    feature_names = None

    for ticker in prices.columns:
        asset_features = build_features_for_asset(prices[ticker])
        if feature_names is None:
            feature_names = list(asset_features.columns)
        all_features.append(asset_features)

    # Align all DataFrames and drop NaN rows (from rolling windows)
    combined = pd.concat(all_features, axis=1, keys=prices.columns)
    combined = combined.dropna()

    # Determine valid date range
    valid_dates = combined.index
    n_dates = len(valid_dates)
    n_assets = len(prices.columns)
    n_features = len(feature_names)

    # Reshape to (T, n_assets, n_features)
    features_3d = np.zeros((n_dates, n_assets, n_features))
    for i, ticker in enumerate(prices.columns):
        features_3d[:, i, :] = combined[ticker].values

    # Also extract returns and prices aligned to feature dates
    returns = np.zeros((n_dates, n_assets))
    price_array = np.zeros((n_dates, n_assets))
    for i, ticker in enumerate(prices.columns):
        log_ret = np.log(prices[ticker] / prices[ticker].shift(1))
        returns[:, i] = log_ret.loc[valid_dates].values
        price_array[:, i] = prices[ticker].loc[valid_dates].values

    # Normalize features to approximately [-1, 1] using rolling z-score
    # This prevents look-ahead bias (unlike global normalization)
    features_normalized = np.zeros_like(features_3d)
    for t in range(lookback, n_dates):
        window = features_3d[t - lookback:t]
        mu = window.mean(axis=0)
        sigma = window.std(axis=0) + 1e-8
        features_normalized[t] = (features_3d[t] - mu) / sigma

    # Clip extreme values
    features_normalized = np.clip(features_normalized, -5, 5)

    return {
        "features": features_normalized[lookback:],
        "raw_features": features_3d[lookback:],
        "returns": returns[lookback:],
        "prices": price_array[lookback:],
        "dates": valid_dates[lookback:],
        "feature_names": feature_names,
        "asset_names": list(prices.columns),
    }
