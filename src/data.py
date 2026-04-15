"""
Data pipeline: download, clean, and prepare multi-asset price data.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def download_prices(
    tickers: List[str],
    start_date: str,
    end_date: str,
    cache_dir: str = "data",
) -> pd.DataFrame:
    """
    Download adjusted close prices for all tickers.
    Caches to CSV to avoid repeated API calls.
    """
    cache_path = os.path.join(cache_dir, "prices.csv")
    os.makedirs(cache_dir, exist_ok=True)

    if os.path.exists(cache_path):
        logger.info(f"Loading cached prices from {cache_path}")
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        # Verify all tickers present
        missing = [t for t in tickers if t not in prices.columns]
        if not missing:
            return prices[tickers]
        logger.info(f"Cache missing tickers: {missing}. Re-downloading.")

    logger.info(f"Downloading {len(tickers)} tickers from {start_date} to {end_date}")
    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=True,
    )

    # yfinance returns MultiIndex columns for multiple tickers
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]]
        prices.columns = tickers

    # Forward-fill then back-fill small gaps (holidays differ across assets)
    prices = prices.ffill().bfill()

    # Drop any rows still containing NaN (beginning of series for newer assets)
    prices = prices.dropna()

    prices.to_csv(cache_path)
    logger.info(f"Saved {len(prices)} rows x {len(prices.columns)} assets to {cache_path}")

    return prices[tickers]


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns."""
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def split_data(
    prices: pd.DataFrame,
    train_end: str,
    val_end: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split prices into train, validation, and test sets.
    Walk-forward: train on past, validate on middle, test on future.
    """
    train = prices.loc[:train_end]
    val = prices.loc[train_end:val_end].iloc[1:]  # Exclude overlap day
    test = prices.loc[val_end:].iloc[1:]

    logger.info(
        f"Data split: Train {len(train)} days ({train.index[0].date()} to {train.index[-1].date()}), "
        f"Val {len(val)} days ({val.index[0].date()} to {val.index[-1].date()}), "
        f"Test {len(test)} days ({test.index[0].date()} to {test.index[-1].date()})"
    )

    return train, val, test


def prepare_data(config: dict) -> Dict[str, pd.DataFrame]:
    """
    Full data pipeline: download, compute returns, split.
    Returns dict with keys: train_prices, val_prices, test_prices,
                            train_returns, val_returns, test_returns
    """
    prices = download_prices(
        tickers=config["data"]["tickers"],
        start_date=config["data"]["start_date"],
        end_date=config["data"]["end_date"],
    )

    train_p, val_p, test_p = split_data(
        prices,
        train_end=config["data"]["train_end"],
        val_end=config["data"]["val_end"],
    )

    return {
        "train_prices": train_p,
        "val_prices": val_p,
        "test_prices": test_p,
        "train_returns": compute_returns(train_p),
        "val_returns": compute_returns(val_p),
        "test_returns": compute_returns(test_p),
        "all_prices": prices,
    }
