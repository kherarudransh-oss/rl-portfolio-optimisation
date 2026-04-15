"""
Evaluation framework for RL portfolio agents.

Walk-forward backtesting, regime analysis, statistical significance testing,
and comparison against classical baselines.
"""

import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.environment import PortfolioEnv
from src.baselines import run_baseline, compute_backtest_metrics

logger = logging.getLogger(__name__)


def backtest_agent(
    model,
    features: np.ndarray,
    returns: np.ndarray,
    prices: np.ndarray,
    dates: np.ndarray,
    asset_names: list,
    config: dict,
    reward_type: str = "differential_sharpe",
) -> Dict:
    """
    Run a trained RL agent through the full test period deterministically.

    Returns dict with portfolio_values, daily_returns, weights_history,
    and computed metrics.
    """
    env = PortfolioEnv(
        features=features,
        returns=returns,
        prices=prices,
        dates=dates,
        asset_names=asset_names,
        initial_cash=config["environment"]["initial_cash"],
        transaction_cost_pct=config["environment"]["transaction_cost_pct"],
        max_weight=config["environment"]["max_weight"],
        episode_length=len(features) - 1,  # Full test period
        reward_type=reward_type,
        normalize_reward=False,
        random_start=False,
    )

    obs, _ = env.reset()
    done = False
    actions = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        done = terminated or truncated

    daily_returns = np.array(env.return_history)
    portfolio_values = np.array(env.portfolio_history)
    weights_history = np.array(env.weight_history)

    metrics = compute_backtest_metrics(
        daily_returns, portfolio_values, env.transaction_cost_total
    )

    return {
        "portfolio_values": portfolio_values,
        "daily_returns": daily_returns,
        "weights_history": weights_history,
        "actions": np.array(actions),
        "metrics": metrics,
        "dates": dates[:len(daily_returns)],
        "transaction_costs": env.transaction_cost_total,
    }


def run_all_baselines(
    returns: np.ndarray,
    prices: np.ndarray,
    config: dict,
) -> Dict[str, Dict]:
    """Run all classical baselines on the test data."""
    strategies = [
        "equal_weight",
        "mean_variance",
        "risk_parity",
        "min_variance",
        "buy_hold_spy",
        "random",
    ]

    results = {}
    for strategy in strategies:
        logger.info(f"Running baseline: {strategy}")
        results[strategy] = run_baseline(
            strategy=strategy,
            returns=returns,
            prices=prices,
            tc_pct=config["environment"]["transaction_cost_pct"],
            initial_cash=config["environment"]["initial_cash"],
            max_weight=config["environment"]["max_weight"],
        )
    return results


def bootstrap_sharpe_ci(
    daily_returns: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval for the annualized Sharpe ratio.
    Returns (point_estimate, lower, upper).
    """
    sharpe_point = np.mean(daily_returns) / (np.std(daily_returns) + 1e-10) * np.sqrt(252)

    bootstrap_sharpes = []
    n = len(daily_returns)
    rng = np.random.default_rng(42)

    for _ in range(n_bootstrap):
        sample = rng.choice(daily_returns, size=n, replace=True)
        s = np.mean(sample) / (np.std(sample) + 1e-10) * np.sqrt(252)
        bootstrap_sharpes.append(s)

    bootstrap_sharpes = np.array(bootstrap_sharpes)
    alpha = (1 - confidence) / 2
    lower = np.percentile(bootstrap_sharpes, alpha * 100)
    upper = np.percentile(bootstrap_sharpes, (1 - alpha) * 100)

    return float(sharpe_point), float(lower), float(upper)


def paired_returns_test(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    test: str = "ttest",
) -> Tuple[float, float]:
    """
    Statistical test for difference in daily returns between two strategies.
    Returns (test_statistic, p_value).
    """
    # Align lengths
    n = min(len(returns_a), len(returns_b))
    a = returns_a[:n]
    b = returns_b[:n]
    diff = a - b

    if test == "ttest":
        stat, pval = stats.ttest_1samp(diff, 0)
    elif test == "wilcoxon":
        stat, pval = stats.wilcoxon(diff)
    else:
        raise ValueError(f"Unknown test: {test}")

    return float(stat), float(pval)


def regime_analysis(
    daily_returns: np.ndarray,
    spy_prices: np.ndarray,
    sma_period: int = 200,
) -> Dict[str, Dict]:
    """
    Break performance into bull/bear/sideways regimes.
    Bull: SPY > 200-day SMA
    Bear: SPY < 200-day SMA
    """
    sma = pd.Series(spy_prices).rolling(sma_period).mean().values
    n = min(len(daily_returns), len(sma))

    returns = daily_returns[:n]
    sma = sma[:n]
    spy = spy_prices[:n]

    bull_mask = spy > sma
    bear_mask = ~bull_mask

    # Remove NaN from SMA warmup
    valid = ~np.isnan(sma)
    bull_mask = bull_mask & valid
    bear_mask = bear_mask & valid

    results = {}
    for name, mask in [("bull", bull_mask), ("bear", bear_mask), ("all", valid)]:
        r = returns[mask]
        if len(r) < 2:
            results[name] = {"sharpe": 0.0, "return": 0.0, "vol": 0.0, "n_days": 0}
            continue

        results[name] = {
            "sharpe": float(np.mean(r) / (np.std(r) + 1e-10) * np.sqrt(252)),
            "return": float(np.mean(r) * 252),
            "vol": float(np.std(r) * np.sqrt(252)),
            "n_days": int(np.sum(mask)),
            "max_dd": float(
                np.min(
                    (np.cumsum(r) - np.maximum.accumulate(np.cumsum(r)))
                )
            ),
        }

    return results


def generate_comparison_table(
    agent_results: Dict[str, Dict],
    baseline_results: Dict[str, Dict],
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """
    Generate a full comparison table of all strategies.
    """
    rows = []

    # Agent results
    for name, result in agent_results.items():
        m = result["metrics"]
        sharpe, ci_lo, ci_hi = bootstrap_sharpe_ci(
            result["daily_returns"], bootstrap_samples
        )
        rows.append({
            "Strategy": name,
            "Total Return": f"{m['total_return']:.2%}",
            "Ann. Return": f"{m['annualized_return']:.2%}",
            "Ann. Vol": f"{m['annualized_volatility']:.2%}",
            "Sharpe": f"{sharpe:.3f}",
            "Sharpe 95% CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "Sortino": f"{m['sortino_ratio']:.3f}",
            "Max DD": f"{m['max_drawdown']:.2%}",
            "Calmar": f"{m['calmar_ratio']:.3f}",
            "Win Rate": f"{m['win_rate']:.1%}",
            "TC": f"${m['total_transaction_costs']:,.0f}",
        })

    # Baseline results
    for name, result in baseline_results.items():
        m = result["metrics"]
        sharpe, ci_lo, ci_hi = bootstrap_sharpe_ci(
            result["daily_returns"], bootstrap_samples
        )
        rows.append({
            "Strategy": name,
            "Total Return": f"{m['total_return']:.2%}",
            "Ann. Return": f"{m['annualized_return']:.2%}",
            "Ann. Vol": f"{m['annualized_volatility']:.2%}",
            "Sharpe": f"{sharpe:.3f}",
            "Sharpe 95% CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "Sortino": f"{m['sortino_ratio']:.3f}",
            "Max DD": f"{m['max_drawdown']:.2%}",
            "Calmar": f"{m['calmar_ratio']:.3f}",
            "Win Rate": f"{m['win_rate']:.1%}",
            "TC": f"${m['total_transaction_costs']:,.0f}",
        })

    return pd.DataFrame(rows)
