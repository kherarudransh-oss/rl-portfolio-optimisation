"""
Unit tests for the portfolio environment.

Validates observation/action space shapes, reward bounds,
weight constraints, transaction cost accounting, and
episode termination logic.
"""

import numpy as np
import pytest
from src.environment import PortfolioEnv


def _make_env(n_assets=5, n_features=3, n_steps=300, **kwargs):
    """Create a test environment with synthetic data."""
    features = np.random.randn(n_steps, n_assets, n_features).astype(np.float32)
    returns = np.random.randn(n_steps, n_assets) * 0.01
    prices = np.cumsum(np.random.randn(n_steps, n_assets) * 0.5 + 100, axis=0)
    prices = np.abs(prices) + 1.0
    dates = np.arange(n_steps)
    asset_names = [f"ASSET_{i}" for i in range(n_assets)]

    defaults = dict(
        features=features,
        returns=returns,
        prices=prices,
        dates=dates,
        asset_names=asset_names,
        initial_cash=1_000_000,
        transaction_cost_pct=0.0005,
        max_weight=0.40,
        episode_length=252,
        reward_type="differential_sharpe",
        normalize_reward=True,
        random_start=False,
    )
    defaults.update(kwargs)
    return PortfolioEnv(**defaults)


class TestObservationSpace:
    def test_obs_shape(self):
        env = _make_env(n_assets=5, n_features=3)
        obs, info = env.reset(seed=42)
        expected = 5 * 3 + (5 + 1) + 5  # features + weights + state
        assert obs.shape == (expected,), f"Expected ({expected},), got {obs.shape}"

    def test_obs_dtype(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        assert obs.dtype == np.float32

    def test_obs_finite(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        assert np.all(np.isfinite(obs))


class TestActionSpace:
    def test_action_shape(self):
        env = _make_env(n_assets=5)
        assert env.action_space.shape == (5,)

    def test_random_action_valid(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)


class TestWeightConstraints:
    def test_weights_sum_to_one(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        for _ in range(10):
            action = env.action_space.sample()
            env.step(action)
        assert abs(np.sum(env.weights) - 1.0) < 1e-6

    def test_max_weight_enforced(self):
        env = _make_env(max_weight=0.40)
        obs, _ = env.reset(seed=42)
        for _ in range(10):
            action = np.ones(env.n_assets)  # Try to push all weights high
            env.step(action)
        # After softmax and clipping, no asset should exceed max_weight
        # (within floating point tolerance)
        assert np.all(env.weights[:env.n_assets] <= 0.40 + 1e-6)

    def test_weights_non_negative(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        for _ in range(20):
            action = env.action_space.sample()
            env.step(action)
        assert np.all(env.weights >= -1e-10)

    def test_initial_cash_position(self):
        env = _make_env()
        env.reset(seed=42)
        assert env.weights[-1] == 1.0, "Should start fully in cash"
        assert np.sum(env.weights[:env.n_assets]) < 1e-10


class TestRewards:
    def test_reward_finite(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        for _ in range(50):
            obs, reward, _, _, _ = env.step(env.action_space.sample())
            assert np.isfinite(reward), f"Reward not finite: {reward}"

    def test_reward_clipping(self):
        env = _make_env(normalize_reward=True)
        obs, _ = env.reset(seed=42)
        for _ in range(50):
            obs, reward, _, _, _ = env.step(env.action_space.sample())
            # After clipping raw reward, penalties can push below -1
            # but the raw component is bounded
            assert reward <= 1.0 + 1e-6

    def test_all_reward_types(self):
        for rtype in ["log_return", "differential_sharpe", "risk_adjusted"]:
            env = _make_env(reward_type=rtype)
            obs, _ = env.reset(seed=42)
            for _ in range(10):
                obs, reward, _, _, _ = env.step(env.action_space.sample())
                assert np.isfinite(reward), f"{rtype} produced non-finite reward"


class TestTransactionCosts:
    def test_tc_deducted(self):
        env = _make_env(transaction_cost_pct=0.01)  # Exaggerated for testing
        env.reset(seed=42)
        initial = env.portfolio_value
        # Take a non-trivial action to generate turnover
        action = np.array([1.0] * env.n_assets, dtype=np.float32)
        env.step(action)
        assert env.transaction_cost_total > 0, "TC should be positive after rebalancing from cash"

    def test_zero_tc_with_no_rebalance(self):
        env = _make_env(transaction_cost_pct=0.01)
        env.reset(seed=42)
        # Step with cash-like action (all zeros => softmax gives ~equal + cash)
        # Then step again with the same action; drift is small so TC should be small
        action = np.zeros(env.n_assets, dtype=np.float32)
        env.step(action)
        tc_after_first = env.transaction_cost_total
        env.step(action)
        tc_after_second = env.transaction_cost_total
        # Second step should have much less TC than first (from cash to equal-ish)
        assert tc_after_second - tc_after_first < tc_after_first


class TestEpisodeTermination:
    def test_terminates_at_episode_length(self):
        env = _make_env(episode_length=50)
        obs, _ = env.reset(seed=42)
        for i in range(60):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                assert i == 49, f"Should terminate at step 50, terminated at {i+1}"
                break
        else:
            pytest.fail("Episode did not terminate")

    def test_info_dict_keys(self):
        env = _make_env()
        obs, info = env.reset(seed=42)
        required_keys = [
            "portfolio_value", "total_return", "current_drawdown",
            "max_drawdown", "sharpe_ratio", "current_step",
            "transaction_costs", "avg_turnover", "weights",
        ]
        for key in required_keys:
            assert key in info, f"Missing key in info: {key}"


class TestConcentrationPenalty:
    def test_equal_weight_zero_penalty(self):
        env = _make_env(n_assets=5)
        env.reset(seed=42)
        equal_weights = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])
        env.weights = equal_weights
        penalty = env._compute_concentration(equal_weights)
        assert abs(penalty) < 1e-6, f"Equal weight penalty should be ~0, got {penalty}"

    def test_concentrated_high_penalty(self):
        env = _make_env(n_assets=5)
        env.reset(seed=42)
        concentrated = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        penalty = env._compute_concentration(concentrated)
        assert abs(penalty - 1.0) < 1e-6, f"Max concentration penalty should be ~1, got {penalty}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
