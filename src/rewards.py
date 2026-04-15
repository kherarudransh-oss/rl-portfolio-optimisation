"""
Reward functions for the portfolio RL agent.

Three reward formulations with different risk/return trade-offs:
1. Log returns (naive baseline)
2. Differential Sharpe ratio (Moody & Saffell, 2001)
3. Custom risk-adjusted reward with drawdown and turnover penalties

NOTE: Turnover and concentration penalties are applied uniformly across all
reward types in PortfolioEnv._compute_reward(). The functions below compute
the raw return signal; the environment composites them with cost terms.
"""

import numpy as np
from typing import Tuple


def compute_log_return_reward(portfolio_return: float) -> float:
    """
    Simplest reward: raw log return of the portfolio.
    Pros: direct signal, easy to interpret.
    Cons: ignores risk entirely, agent may take extreme positions.
    """
    return portfolio_return * 100  # Scale up for numerical stability


def compute_differential_sharpe_reward(
    portfolio_return: float,
    A_prev: float,
    B_prev: float,
    eta: float = 0.01,
) -> Tuple[float, float, float]:
    """
    Differential Sharpe ratio (Moody & Saffell, 2001).

    Provides a recursive, online estimate of the gradient of the Sharpe ratio
    with respect to the current return. This gives the agent a reward signal
    that captures both return and risk without requiring a full episode to compute.

    The update rules maintain exponential moving averages:
        A_t = A_{t-1} + eta * (R_t - A_{t-1})        (running mean of returns)
        B_t = B_{t-1} + eta * (R_t^2 - B_{t-1})      (running mean of squared returns)

    The differential Sharpe is then:
        D_t = (B_{t-1} * (R_t - A_{t-1}) - 0.5 * A_{t-1} * (R_t^2 - B_{t-1}))
              / (B_{t-1} - A_{t-1}^2)^(3/2)

    Args:
        portfolio_return: Current period log return
        A_prev: Running mean of returns from previous step
        B_prev: Running mean of squared returns from previous step
        eta: EMA decay rate (smaller = longer memory)

    Returns:
        (reward, A_new, B_new)
    """
    R = portfolio_return

    # Update running statistics
    A_new = A_prev + eta * (R - A_prev)
    B_new = B_prev + eta * (R ** 2 - B_prev)

    # Compute differential Sharpe
    denom = B_prev - A_prev ** 2
    if denom < 1e-12:
        # Not enough variance accumulated yet; fall back to return
        reward = R * 100
    else:
        numerator = B_prev * (R - A_prev) - 0.5 * A_prev * (R ** 2 - B_prev)
        reward = numerator / (denom ** 1.5 + 1e-10)

    return float(reward), float(A_new), float(B_new)


def compute_risk_adjusted_reward(
    portfolio_return: float,
    current_drawdown: float,
    turnover: float,
    lambda_drawdown: float = 2.0,
    lambda_turnover: float = 0.5,
) -> float:
    """
    Custom risk-adjusted reward combining return, drawdown penalty, and
    transaction cost penalty.

    reward = R_t - lambda_dd * max(0, -drawdown_t)^2 - lambda_to * turnover_t

    The quadratic drawdown penalty makes the agent increasingly averse to
    deeper drawdowns (a 10% drawdown is penalized 4x more than a 5% drawdown).
    The linear turnover penalty discourages excessive trading.

    Args:
        portfolio_return: Current period log return
        current_drawdown: Current drawdown as fraction (negative value)
        turnover: Sum of absolute weight changes
        lambda_drawdown: Drawdown penalty coefficient
        lambda_turnover: Turnover penalty coefficient
    """
    # Scale return
    r = portfolio_return * 100

    # Quadratic drawdown penalty (drawdown is negative, so we negate and square)
    dd_penalty = lambda_drawdown * max(0, -current_drawdown) ** 2

    # Linear turnover penalty
    to_penalty = lambda_turnover * turnover

    reward = r - dd_penalty - to_penalty
    return float(reward)
