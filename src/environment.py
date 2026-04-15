"""
Custom Gymnasium environment for multi-asset portfolio management.

State: [lookback window of features per asset] + [current portfolio weights] + [portfolio state]
Action: target portfolio weights (continuous, softmax-normalized)
Reward: configurable (log returns, differential Sharpe, risk-adjusted)

Key design decisions:
    1. Turnover and concentration penalties are applied to ALL reward types,
       not just risk_adjusted. This prevents reward hacking where the agent
       exploits unconstrained action distributions to take extreme positions.
    2. Actions pass through softmax for normalization, then max-weight
       clipping, then renormalization. Cash is implicit (logit fixed at 0).
    3. Portfolio value updates use log returns for numerical stability.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple, Dict, Any

from src.rewards import (
    compute_log_return_reward,
    compute_differential_sharpe_reward,
    compute_risk_adjusted_reward,
)


class PortfolioEnv(gym.Env):
    """
    Multi-asset portfolio management environment.

    Observation space:
        Flattened vector containing:
        - Technical features for each asset (n_assets * n_features)
        - Current portfolio weights (n_assets + 1 for cash)
        - Portfolio state: [portfolio_value_normalized, unrealized_pnl,
          current_drawdown, time_since_rebalance, days_remaining_fraction]

    Action space:
        Continuous vector of size (n_assets,). Passed through softmax
        with cash to produce target weights summing to 1.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        features: np.ndarray,
        returns: np.ndarray,
        prices: np.ndarray,
        dates: np.ndarray,
        asset_names: list,
        initial_cash: float = 1_000_000,
        transaction_cost_pct: float = 0.0005,
        max_weight: float = 0.40,
        episode_length: int = 252,
        reward_type: str = "differential_sharpe",
        risk_lambda: float = 2.0,
        turnover_lambda: float = 0.5,
        concentration_lambda: float = 0.1,
        normalize_reward: bool = True,
        random_start: bool = True,
    ):
        super().__init__()

        self.features = features            # (T, n_assets, n_features)
        self.returns = returns              # (T, n_assets)
        self.prices = prices                # (T, n_assets)
        self.dates = dates
        self.asset_names = asset_names

        self.n_assets = features.shape[1]
        self.n_features = features.shape[2]
        self.n_steps_total = features.shape[0]

        self.initial_cash = initial_cash
        self.tc_pct = transaction_cost_pct
        self.max_weight = max_weight
        self.episode_length = episode_length
        self.reward_type = reward_type
        self.risk_lambda = risk_lambda
        self.turnover_lambda = turnover_lambda
        self.concentration_lambda = concentration_lambda
        self.normalize_reward = normalize_reward
        self.random_start = random_start

        # Portfolio state dimensions
        self.n_portfolio_state = 5  # [norm_value, pnl, drawdown, time_frac, days_remaining]
        n_weights = self.n_assets + 1  # Including cash

        # Observation: features (flattened) + weights + portfolio state
        obs_dim = (self.n_assets * self.n_features) + n_weights + self.n_portfolio_state
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Action: raw logits for n_assets (cash weight is implicit: 1 - sum)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_assets,), dtype=np.float32
        )

        # Internal state (reset in reset())
        self._reset_internal()

    def _reset_internal(self):
        """Initialize all internal tracking variables."""
        self.current_step = 0
        self.start_idx = 0
        self.portfolio_value = self.initial_cash
        self.peak_value = self.initial_cash
        self.weights = np.zeros(self.n_assets + 1)
        self.weights[-1] = 1.0  # Start fully in cash
        self.portfolio_history = []
        self.weight_history = []
        self.return_history = []
        self.turnover_history = []
        self.transaction_cost_total = 0.0

        # Differential Sharpe running stats
        self.A_prev = 0.0  # Running mean of returns
        self.B_prev = 0.0  # Running mean of squared returns
        self.ds_eta = 0.01  # EMA decay for differential Sharpe

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Reset environment for a new episode."""
        super().reset(seed=seed)

        self._reset_internal()

        # Random starting point within valid range
        max_start = self.n_steps_total - self.episode_length - 1
        if max_start <= 0:
            self.start_idx = 0
        elif self.random_start:
            self.start_idx = self.np_random.integers(0, max_start)
        else:
            self.start_idx = 0

        self.portfolio_history.append(self.portfolio_value)

        obs = self._get_observation()
        info = self._get_info()

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one trading day.

        1. Convert action to target weights (softmax with constraints)
        2. Compute transaction costs from rebalancing
        3. Apply market returns
        4. Compute reward
        5. Update state
        """
        # 1. Convert action to target weights
        target_weights = self._action_to_weights(action)

        # 2. Compute turnover and transaction costs
        old_weights = self.weights.copy()
        turnover = np.sum(np.abs(target_weights - old_weights))
        tc = turnover * self.tc_pct * self.portfolio_value
        self.transaction_cost_total += tc
        self.portfolio_value -= tc

        # 3. Apply the new weights
        self.weights = target_weights.copy()

        # 4. Get market returns for this step
        t = self.start_idx + self.current_step
        if t >= self.n_steps_total:
            # Edge case: ran out of data
            return self._get_observation(), 0.0, True, False, self._get_info()

        asset_returns = self.returns[t]  # (n_assets,)

        # Portfolio return (weighted sum of asset returns, cash earns 0)
        portfolio_return = np.sum(self.weights[:self.n_assets] * asset_returns)

        # Update portfolio value
        self.portfolio_value *= np.exp(portfolio_return)

        # Update weights to reflect price changes (drift)
        drifted = self.weights[:self.n_assets] * np.exp(asset_returns)
        total = np.sum(drifted) + self.weights[-1]  # Cash unchanged
        if total > 0:
            self.weights[:self.n_assets] = drifted / total
            self.weights[-1] = self.weights[-1] / total

        # Update peak for drawdown
        self.peak_value = max(self.peak_value, self.portfolio_value)

        # 5. Compute reward
        reward = self._compute_reward(portfolio_return, turnover)

        # 6. Record history
        self.portfolio_history.append(self.portfolio_value)
        self.return_history.append(portfolio_return)
        self.weight_history.append(self.weights.copy())
        self.turnover_history.append(turnover)

        # 7. Advance step
        self.current_step += 1

        # 8. Check termination
        terminated = self.current_step >= self.episode_length
        truncated = (self.start_idx + self.current_step) >= self.n_steps_total

        obs = self._get_observation()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def _action_to_weights(self, action: np.ndarray) -> np.ndarray:
        """
        Convert raw action to valid portfolio weights.
        Uses softmax to ensure non-negativity and normalization.
        Applies max weight constraint via clipping and renormalization.
        """
        # Concatenate cash logit (fixed at 0, so cash gets baseline allocation)
        logits = np.concatenate([action, [0.0]])

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
        weights = exp_logits / (np.sum(exp_logits) + 1e-10)

        # Enforce max weight constraint
        weights[:self.n_assets] = np.clip(weights[:self.n_assets], 0.0, self.max_weight)

        # Renormalize
        total = np.sum(weights)
        if total > 0:
            weights = weights / total

        return weights

    def _compute_concentration(self, weights: np.ndarray) -> float:
        """
        Compute portfolio concentration penalty using normalized HHI.

        HHI ranges from 1/N (equal weight) to 1.0 (single asset).
        We normalize so the penalty is 0 for equal weight and 1 for max concentration.
        This discourages the agent from piling into a single asset
        even when market conditions temporarily favor it.
        """
        asset_weights = weights[:self.n_assets]
        w_sum = np.sum(asset_weights)
        if w_sum < 1e-8:
            return 0.0
        # Normalize to get allocation among risky assets only
        w_normalized = asset_weights / (w_sum + 1e-10)
        hhi = np.sum(w_normalized ** 2)
        # Normalized HHI: 0 at equal weight, 1 at full concentration
        hhi_min = 1.0 / self.n_assets
        hhi_normalized = (hhi - hhi_min) / (1.0 - hhi_min + 1e-10)
        return float(hhi_normalized)

    def _compute_reward(self, portfolio_return: float, turnover: float) -> float:
        """
        Compute reward based on configured reward type.

        All reward types receive turnover and concentration penalties.
        This is critical: without these penalties on differential_sharpe,
        the PPO agent exploits widening action distributions to take
        extreme directional bets, producing unrealistic Sharpe ratios.
        """
        if self.reward_type == "log_return":
            raw_reward = compute_log_return_reward(portfolio_return)

        elif self.reward_type == "differential_sharpe":
            raw_reward, self.A_prev, self.B_prev = compute_differential_sharpe_reward(
                portfolio_return, self.A_prev, self.B_prev, self.ds_eta
            )

        elif self.reward_type == "risk_adjusted":
            drawdown = (self.portfolio_value - self.peak_value) / (self.peak_value + 1e-10)
            raw_reward = compute_risk_adjusted_reward(
                portfolio_return, drawdown, turnover,
                self.risk_lambda, self.turnover_lambda
            )

        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

        # Clip the raw return signal BEFORE applying penalties.
        # Without this, large positive raw rewards (e.g., diff Sharpe = 3.0)
        # absorb the penalties entirely: 3.0 - 0.4 - 0.05 = 2.55, clipped to 1.0,
        # same as 3.0 - 0.0 - 0.0 = 3.0 clipped to 1.0. The agent sees no
        # difference between churning and holding, so it ignores the penalties.
        # By clipping first, a reward of 1.0 minus penalties 0.45 = 0.55,
        # giving the agent a clear incentive to reduce turnover.
        if self.normalize_reward:
            raw_reward = np.clip(raw_reward, -1.0, 1.0)

        # Apply turnover penalty to all reward types
        # For risk_adjusted, this results in a double penalty on turnover,
        # which is intentional: the agent should be especially conservative
        # about trading when using the risk-adjusted objective.
        turnover_penalty = self.turnover_lambda * turnover

        # Apply concentration penalty (HHI-based)
        concentration_penalty = self.concentration_lambda * self._compute_concentration(self.weights)

        reward = raw_reward - turnover_penalty - concentration_penalty

        return float(reward)

    def _get_observation(self) -> np.ndarray:
        """Construct the observation vector."""
        t = self.start_idx + self.current_step

        # Clamp to valid range
        t = min(t, self.n_steps_total - 1)

        # Technical features (flattened across assets)
        features_flat = self.features[t].flatten()  # (n_assets * n_features,)

        # Current weights
        weights = self.weights.copy()  # (n_assets + 1,)

        # Portfolio state
        norm_value = self.portfolio_value / self.initial_cash - 1.0
        pnl = (self.portfolio_value - self.initial_cash) / self.initial_cash
        drawdown = (self.portfolio_value - self.peak_value) / (self.peak_value + 1e-10)
        time_frac = self.current_step / max(self.episode_length, 1)
        days_remaining = 1.0 - time_frac

        portfolio_state = np.array([
            norm_value, pnl, drawdown, time_frac, days_remaining
        ])

        obs = np.concatenate([features_flat, weights, portfolio_state]).astype(np.float32)
        return obs

    def _get_info(self) -> dict:
        """Return info dict with portfolio metrics."""
        returns_arr = np.array(self.return_history) if self.return_history else np.array([0.0])

        info = {
            "portfolio_value": self.portfolio_value,
            "total_return": (self.portfolio_value / self.initial_cash) - 1.0,
            "current_drawdown": (self.portfolio_value - self.peak_value) / (self.peak_value + 1e-10),
            "max_drawdown": self._compute_max_drawdown(),
            "sharpe_ratio": self._compute_sharpe(returns_arr),
            "current_step": self.current_step,
            "transaction_costs": self.transaction_cost_total,
            "avg_turnover": np.mean(self.turnover_history) if self.turnover_history else 0.0,
            "weights": self.weights.copy(),
        }
        return info

    def _compute_max_drawdown(self) -> float:
        """Compute maximum drawdown from portfolio history."""
        if len(self.portfolio_history) < 2:
            return 0.0
        values = np.array(self.portfolio_history)
        peak = np.maximum.accumulate(values)
        drawdowns = (values - peak) / (peak + 1e-10)
        return float(np.min(drawdowns))

    def _compute_sharpe(self, returns: np.ndarray) -> float:
        """Annualized Sharpe ratio from daily returns."""
        if len(returns) < 2 or np.std(returns) < 1e-10:
            return 0.0
        return float(np.mean(returns) / np.std(returns) * np.sqrt(252))
