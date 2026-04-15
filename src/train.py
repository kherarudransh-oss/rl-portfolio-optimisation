"""
Training pipeline for RL portfolio agents.
Supports PPO, SAC, TD3, A2C via Stable-Baselines3.
Hyperparameter optimization via Optuna.
Experiment tracking via Weights & Biases.
"""

import os
import logging
from typing import Dict, Optional, Any

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3, A2C
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CallbackList,
    BaseCallback,
)
from stable_baselines3.common.monitor import Monitor

from src.environment import PortfolioEnv

logger = logging.getLogger(__name__)

ALGO_MAP = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "A2C": A2C,
}

# Bounds for the policy's log standard deviation parameter.
# Without clamping, PPO's learned std can grow unboundedly (observed: 1.0 -> 2.58
# over 500K steps), allowing the agent to take increasingly extreme bets.
# max_log_std = 0.0 caps std at 1.0; min_log_std = -2.0 floors it at ~0.14.
# This range lets the policy explore early but converge to tighter distributions.
LOG_STD_MAX = 0.0
LOG_STD_MIN = -2.0


class StdClampCallback(BaseCallback):
    """
    Clamp the policy's log_std parameter after every gradient step.

    In PPO's Gaussian policy, the standard deviation of the action distribution
    is parameterized as exp(log_std) where log_std is a learnable parameter.
    Without constraints, gradient updates can push log_std arbitrarily high,
    especially when the reward structure incentivizes exploration (e.g.,
    differential Sharpe on trending markets).

    This callback enforces hard bounds on log_std after each environment step,
    effectively bounding the action noise. The clamping is applied in-place
    to the parameter tensor so it takes effect before the next forward pass.

    Default bounds:
        log_std in [-2.0, 0.0] => std in [0.135, 1.0]
    """

    def __init__(
        self,
        max_log_std: float = LOG_STD_MAX,
        min_log_std: float = LOG_STD_MIN,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.max_log_std = max_log_std
        self.min_log_std = min_log_std

    def _on_step(self) -> bool:
        for name, param in self.model.policy.named_parameters():
            if "log_std" in name:
                param.data.clamp_(self.min_log_std, self.max_log_std)
        return True


class WandbCallback(BaseCallback):
    """Log training metrics to Weights & Biases."""

    def __init__(self, log_freq: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq == 0:
            try:
                import wandb
                if wandb.run is not None:
                    logs = {}
                    if len(self.model.ep_info_buffer) > 0:
                        logs["rollout/ep_rew_mean"] = np.mean(
                            [ep["r"] for ep in self.model.ep_info_buffer]
                        )
                        logs["rollout/ep_len_mean"] = np.mean(
                            [ep["l"] for ep in self.model.ep_info_buffer]
                        )
                    logs["time/total_timesteps"] = self.num_timesteps
                    wandb.log(logs, step=self.num_timesteps)
            except ImportError:
                pass
        return True


class PortfolioMetricsCallback(BaseCallback):
    """Log portfolio-specific metrics during training."""

    def __init__(self, eval_env: gym.Env, eval_freq: int = 5000, verbose: int = 0):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.best_sharpe = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            obs, _ = self.eval_env.reset()
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                done = terminated or truncated

            sharpe = info.get("sharpe_ratio", 0.0)
            total_ret = info.get("total_return", 0.0)
            max_dd = info.get("max_drawdown", 0.0)

            if self.verbose:
                logger.info(
                    f"Step {self.num_timesteps}: Sharpe={sharpe:.3f}, "
                    f"Return={total_ret:.2%}, MaxDD={max_dd:.2%}"
                )

            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({
                        "eval/sharpe_ratio": sharpe,
                        "eval/total_return": total_ret,
                        "eval/max_drawdown": max_dd,
                        "eval/portfolio_value": info.get("portfolio_value", 0),
                        "eval/avg_turnover": info.get("avg_turnover", 0),
                    }, step=self.num_timesteps)
            except ImportError:
                pass

            # Save best model
            if sharpe > self.best_sharpe:
                self.best_sharpe = sharpe
                self.model.save(os.path.join("results", "best_model"))
                if self.verbose:
                    logger.info(f"New best Sharpe: {sharpe:.4f}")

        return True


def make_env(
    features: np.ndarray,
    returns: np.ndarray,
    prices: np.ndarray,
    dates: np.ndarray,
    asset_names: list,
    config: dict,
    reward_type: str = "differential_sharpe",
    random_start: bool = True,
) -> gym.Env:
    """Create a PortfolioEnv wrapped in Monitor."""
    env_config = config["environment"]
    env = PortfolioEnv(
        features=features,
        returns=returns,
        prices=prices,
        dates=dates,
        asset_names=asset_names,
        initial_cash=env_config["initial_cash"],
        transaction_cost_pct=env_config["transaction_cost_pct"],
        max_weight=env_config["max_weight"],
        episode_length=env_config["episode_length"],
        reward_type=reward_type,
        turnover_lambda=env_config.get("turnover_lambda", 0.5),
        concentration_lambda=env_config.get("concentration_lambda", 0.1),
        normalize_reward=env_config["normalize_reward"],
        random_start=random_start,
    )
    return Monitor(env)


def train_agent(
    algo_name: str,
    train_features: np.ndarray,
    train_returns: np.ndarray,
    train_prices: np.ndarray,
    train_dates: np.ndarray,
    val_features: np.ndarray,
    val_returns: np.ndarray,
    val_prices: np.ndarray,
    val_dates: np.ndarray,
    asset_names: list,
    config: dict,
    reward_type: str = "differential_sharpe",
    hyperparams: Optional[Dict] = None,
    save_dir: str = "results",
    use_wandb: bool = False,
) -> Any:
    """
    Train an RL agent on the portfolio environment.

    Args:
        algo_name: One of 'PPO', 'SAC', 'TD3', 'A2C'
        train_*: Training data arrays
        val_*: Validation data arrays
        asset_names: List of ticker strings
        config: Full config dict
        reward_type: Which reward function to use
        hyperparams: Override default hyperparameters (for Optuna)
        save_dir: Directory for saving models and logs
        use_wandb: Whether to log to Weights & Biases

    Returns:
        Trained SB3 model
    """
    os.makedirs(save_dir, exist_ok=True)

    # Create training environment
    train_env = make_env(
        train_features, train_returns, train_prices, train_dates,
        asset_names, config, reward_type, random_start=True
    )

    # Create validation environment (deterministic start)
    val_env = make_env(
        val_features, val_returns, val_prices, val_dates,
        asset_names, config, reward_type, random_start=False
    )

    # Get algorithm class
    AlgoClass = ALGO_MAP[algo_name]

    # Build hyperparameters
    algo_config = config["training"].get(algo_name.lower(), {})
    if hyperparams:
        algo_config.update(hyperparams)

    total_timesteps = algo_config.pop("total_timesteps", 500_000)
    policy = algo_config.pop("policy", "MlpPolicy")
    policy_kwargs = algo_config.pop("policy_kwargs", None)

    # Initialize policy_kwargs with constrained log_std for on-policy algorithms.
    # log_std_init = -1.0 gives an initial std of ~0.37, which provides
    # moderate exploration without the extreme actions that come from std > 1.
    if policy_kwargs is None:
        policy_kwargs = {}

    if algo_name in ["PPO", "A2C"]:
        if "log_std_init" not in policy_kwargs:
            policy_kwargs["log_std_init"] = -1.0

    # Handle policy_kwargs net_arch
    if "net_arch" in policy_kwargs:
        arch = policy_kwargs["net_arch"]
        if isinstance(arch, dict):
            policy_kwargs["net_arch"] = {k: list(v) for k, v in arch.items()}
        elif isinstance(arch, list):
            policy_kwargs["net_arch"] = list(arch)

    # Filter out non-SB3 params
    valid_params = {}
    for k, v in algo_config.items():
        if k not in ["algorithms"]:
            valid_params[k] = v

    logger.info(f"Training {algo_name} with reward={reward_type}, timesteps={total_timesteps}")
    logger.info(f"Hyperparameters: {valid_params}")
    logger.info(f"Policy kwargs: {policy_kwargs}")

    # Create model
    model = AlgoClass(
        policy,
        train_env,
        policy_kwargs=policy_kwargs,
        tensorboard_log=os.path.join(save_dir, "tb_logs"),
        verbose=1,
        device="auto",
        **valid_params,
    )

    # Set up callbacks
    callbacks = []

    # Std clamping callback (on-policy algorithms only)
    # This is the primary fix for reward hacking: even with a good log_std_init,
    # gradient updates can push log_std upward during training. The callback
    # enforces hard bounds after every environment step.
    if algo_name in ["PPO", "A2C"]:
        std_clamp_cb = StdClampCallback(
            max_log_std=LOG_STD_MAX,
            min_log_std=LOG_STD_MIN,
            verbose=1,
        )
        callbacks.append(std_clamp_cb)

    # Portfolio metrics callback
    metrics_cb = PortfolioMetricsCallback(
        eval_env=val_env,
        eval_freq=5000,
        verbose=1,
    )
    callbacks.append(metrics_cb)

    # WandB callback
    if use_wandb:
        callbacks.append(WandbCallback(log_freq=100))

    # Train
    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList(callbacks),
        progress_bar=True,
    )

    # Save final model
    model_path = os.path.join(save_dir, f"{algo_name}_{reward_type}_final")
    model.save(model_path)
    logger.info(f"Model saved to {model_path}")

    return model


def optuna_objective(
    trial,
    algo_name: str,
    train_features: np.ndarray,
    train_returns: np.ndarray,
    train_prices: np.ndarray,
    train_dates: np.ndarray,
    val_features: np.ndarray,
    val_returns: np.ndarray,
    val_prices: np.ndarray,
    val_dates: np.ndarray,
    asset_names: list,
    config: dict,
    reward_type: str = "differential_sharpe",
) -> float:
    """Optuna objective function for hyperparameter optimization."""

    # Sample hyperparameters
    search = config.get("optuna", {}).get("search_space", {})

    lr = trial.suggest_float("learning_rate", *search.get("learning_rate", [1e-5, 1e-2]), log=True)
    gamma = trial.suggest_float("gamma", *search.get("gamma", [0.95, 0.999]))
    net_size = trial.suggest_int("net_arch_size", *search.get("net_arch_size", [64, 512]), step=64)
    n_layers = trial.suggest_int("n_layers", *search.get("n_layers", [1, 3]))

    hyperparams = {
        "learning_rate": lr,
        "gamma": gamma,
    }

    policy_kwargs = {
        "net_arch": [net_size] * n_layers,
        "log_std_init": -1.0,
    }

    if algo_name in ["PPO", "A2C"]:
        batch_size = trial.suggest_int("batch_size", 32, 512, step=32)
        n_steps = trial.suggest_int("n_steps", 512, 4096, step=256)
        ent_coef = trial.suggest_float("ent_coef", 1e-4, 0.1, log=True)
        hyperparams.update({
            "batch_size": batch_size,
            "n_steps": n_steps,
            "ent_coef": ent_coef,
        })
    else:
        batch_size = trial.suggest_int("batch_size", 64, 512, step=64)
        hyperparams["batch_size"] = batch_size

    hyperparams["policy_kwargs"] = policy_kwargs
    hyperparams["total_timesteps"] = 200_000  # Shorter for HPO

    try:
        model = train_agent(
            algo_name=algo_name,
            train_features=train_features,
            train_returns=train_returns,
            train_prices=train_prices,
            train_dates=train_dates,
            val_features=val_features,
            val_returns=val_returns,
            val_prices=val_prices,
            val_dates=val_dates,
            asset_names=asset_names,
            config=config,
            reward_type=reward_type,
            hyperparams=hyperparams,
            save_dir=f"results/optuna_trial_{trial.number}",
            use_wandb=False,
        )

        # Evaluate on validation set
        val_env = make_env(
            val_features, val_returns, val_prices, val_dates,
            asset_names, config, reward_type, random_start=False
        )

        obs, _ = val_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = val_env.step(action)
            done = terminated or truncated

        sharpe = info.get("sharpe_ratio", -10.0)
        return sharpe

    except Exception as e:
        logger.warning(f"Trial {trial.number} failed: {e}")
        return -10.0
