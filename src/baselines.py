"""
Classical portfolio baselines for benchmarking against RL agents.

Implements:
1. Equal weight (1/N)
2. Mean-variance optimization (Markowitz)
3. Risk parity (inverse volatility)
4. Minimum variance
5. Buy-and-hold SPY (market benchmark)
6. Random allocation (sanity check)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize


def run_baseline(
    strategy: str,
    returns: np.ndarray,
    prices: np.ndarray,
    lookback: int = 252,
    rebalance_freq: int = 21,  # Monthly
    tc_pct: float = 0.0005,
    max_weight: float = 0.40,
    initial_cash: float = 1_000_000,
    spy_index: int = 0,
) -> Dict:
    """
    Run a baseline portfolio strategy and return full backtest results.

    Args:
        strategy: One of 'equal_weight', 'mean_variance', 'risk_parity',
                  'min_variance', 'buy_hold_spy', 'random'
        returns: (T, n_assets) daily log returns
        prices: (T, n_assets) daily prices
        lookback: Rolling window for covariance estimation
        rebalance_freq: Days between rebalances
        tc_pct: Transaction cost as fraction
        max_weight: Maximum weight per asset
        initial_cash: Starting portfolio value
        spy_index: Column index of SPY in the returns array

    Returns:
        Dict with portfolio_values, weights_history, daily_returns, metrics
    """
    T, n_assets = returns.shape
    portfolio_value = initial_cash
    weights = np.ones(n_assets) / n_assets  # Start equal
    peak_value = initial_cash

    portfolio_values = [initial_cash]
    daily_returns_list = []
    weights_history = [weights.copy()]
    turnover_list = []
    total_tc = 0.0

    for t in range(T):
        # Rebalance check
        if t % rebalance_freq == 0 and t > 0:
            if strategy == "equal_weight":
                target = np.ones(n_assets) / n_assets

            elif strategy == "mean_variance":
                target = _mean_variance_weights(
                    returns[max(0, t - lookback):t], max_weight
                )

            elif strategy == "risk_parity":
                target = _risk_parity_weights(
                    returns[max(0, t - lookback):t], max_weight
                )

            elif strategy == "min_variance":
                target = _min_variance_weights(
                    returns[max(0, t - lookback):t], max_weight
                )

            elif strategy == "buy_hold_spy":
                target = np.zeros(n_assets)
                target[spy_index] = 1.0

            elif strategy == "random":
                target = np.random.dirichlet(np.ones(n_assets))
                target = np.clip(target, 0, max_weight)
                target = target / target.sum()

            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            # Transaction costs
            turnover = np.sum(np.abs(target - weights))
            tc = turnover * tc_pct * portfolio_value
            total_tc += tc
            portfolio_value -= tc
            turnover_list.append(turnover)

            weights = target.copy()

        # Apply market returns
        port_ret = np.sum(weights * returns[t])
        portfolio_value *= np.exp(port_ret)

        # Drift weights
        drifted = weights * np.exp(returns[t])
        total = np.sum(drifted)
        if total > 0:
            weights = drifted / total

        peak_value = max(peak_value, portfolio_value)

        portfolio_values.append(portfolio_value)
        daily_returns_list.append(port_ret)
        weights_history.append(weights.copy())

    daily_returns_arr = np.array(daily_returns_list)
    portfolio_values_arr = np.array(portfolio_values)

    return {
        "strategy": strategy,
        "portfolio_values": portfolio_values_arr,
        "daily_returns": daily_returns_arr,
        "weights_history": np.array(weights_history),
        "metrics": compute_backtest_metrics(daily_returns_arr, portfolio_values_arr, total_tc),
    }


def _mean_variance_weights(
    returns: np.ndarray,
    max_weight: float = 0.40,
    risk_aversion: float = 1.0,
) -> np.ndarray:
    """Markowitz mean-variance optimization."""
    n = returns.shape[1]
    mu = np.mean(returns, axis=0) * 252  # Annualized
    cov = np.cov(returns, rowvar=False) * 252  # Annualized

    # Add small regularization for numerical stability
    cov += np.eye(n) * 1e-6

    def objective(w):
        ret = w @ mu
        risk = w @ cov @ w
        return -(ret - risk_aversion * risk)  # Maximize utility

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_weight)] * n

    x0 = np.ones(n) / n
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)

    if result.success:
        return result.x
    return np.ones(n) / n  # Fallback to equal weight


def _risk_parity_weights(
    returns: np.ndarray,
    max_weight: float = 0.40,
) -> np.ndarray:
    """Inverse volatility weighting (simplified risk parity)."""
    vols = np.std(returns, axis=0) * np.sqrt(252)
    inv_vols = 1.0 / (vols + 1e-10)
    weights = inv_vols / np.sum(inv_vols)
    weights = np.clip(weights, 0, max_weight)
    return weights / weights.sum()


def _min_variance_weights(
    returns: np.ndarray,
    max_weight: float = 0.40,
) -> np.ndarray:
    """Global minimum variance portfolio."""
    n = returns.shape[1]
    cov = np.cov(returns, rowvar=False) * 252
    cov += np.eye(n) * 1e-6

    def objective(w):
        return w @ cov @ w

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, max_weight)] * n

    x0 = np.ones(n) / n
    result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)

    if result.success:
        return result.x
    return np.ones(n) / n


def compute_backtest_metrics(
    daily_returns: np.ndarray,
    portfolio_values: np.ndarray,
    total_tc: float,
) -> Dict:
    """Compute standard portfolio performance metrics."""
    if len(daily_returns) < 2:
        return {}

    ann_return = np.mean(daily_returns) * 252
    ann_vol = np.std(daily_returns) * np.sqrt(252)
    sharpe = ann_return / (ann_vol + 1e-10)

    # Sortino (downside deviation only)
    downside = daily_returns[daily_returns < 0]
    downside_std = np.std(downside) * np.sqrt(252) if len(downside) > 0 else 1e-10
    sortino = ann_return / (downside_std + 1e-10)

    # Max drawdown
    peak = np.maximum.accumulate(portfolio_values)
    drawdowns = (portfolio_values - peak) / (peak + 1e-10)
    max_dd = float(np.min(drawdowns))

    # Calmar ratio
    calmar = ann_return / (abs(max_dd) + 1e-10)

    # Win rate
    win_rate = np.mean(daily_returns > 0) if len(daily_returns) > 0 else 0.0

    total_return = (portfolio_values[-1] / portfolio_values[0]) - 1.0

    return {
        "total_return": float(total_return),
        "annualized_return": float(ann_return),
        "annualized_volatility": float(ann_vol),
        "sharpe_ratio": float(sharpe),
        "sortino_ratio": float(sortino),
        "max_drawdown": float(max_dd),
        "calmar_ratio": float(calmar),
        "win_rate": float(win_rate),
        "total_transaction_costs": float(total_tc),
    }
