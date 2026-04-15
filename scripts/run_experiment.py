"""
Main experiment runner for RL Portfolio Optimization.

Usage:
    python scripts/run_experiment.py                          # Full pipeline
    python scripts/run_experiment.py --algo PPO               # Single algorithm
    python scripts/run_experiment.py --hpo --algo PPO         # HPO for PPO
    python scripts/run_experiment.py --baselines-only         # Just baselines
"""

import os
import sys
import argparse
import logging
import json
from datetime import datetime

import numpy as np
import yaml
import optuna

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import prepare_data
from src.features import build_feature_matrix
from src.train import train_agent, optuna_objective
from src.evaluation import (
    backtest_agent,
    run_all_baselines,
    generate_comparison_table,
    regime_analysis,
    bootstrap_sharpe_ci,
    paired_returns_test,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/default.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="RL Portfolio Optimization")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file path")
    parser.add_argument("--algo", default=None, help="Single algorithm to train (PPO, SAC, TD3, A2C)")
    parser.add_argument("--reward", default="differential_sharpe", help="Reward function")
    parser.add_argument("--hpo", action="store_true", help="Run hyperparameter optimization")
    parser.add_argument("--hpo-trials", type=int, default=100, help="Number of Optuna trials")
    parser.add_argument("--baselines-only", action="store_true", help="Only run baselines")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--save-dir", default="results", help="Output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(args.save_dir, exist_ok=True)

    # Initialize WandB
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=config.get("wandb", {}).get("project", "rl-portfolio"),
                config=config,
                name=f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            )
        except Exception as e:
            logger.warning(f"WandB initialization failed: {e}. Continuing without WandB.")
            use_wandb = False

    # =====================================================
    # Step 1: Data Pipeline
    # =====================================================
    logger.info("=" * 60)
    logger.info("STEP 1: DATA PIPELINE")
    logger.info("=" * 60)

    data = prepare_data(config)

    # Build features for each split
    logger.info("Building feature matrices...")
    train_fm = build_feature_matrix(data["train_prices"], config["features"]["lookback_window"])
    val_fm = build_feature_matrix(data["val_prices"], config["features"]["lookback_window"])
    test_fm = build_feature_matrix(data["test_prices"], config["features"]["lookback_window"])

    logger.info(f"Train: {train_fm['features'].shape}, Val: {val_fm['features'].shape}, Test: {test_fm['features'].shape}")
    logger.info(f"Assets: {train_fm['asset_names']}")
    logger.info(f"Features per asset: {train_fm['feature_names']}")

    # =====================================================
    # Step 2: Baselines
    # =====================================================
    logger.info("=" * 60)
    logger.info("STEP 2: CLASSICAL BASELINES")
    logger.info("=" * 60)

    baseline_results = run_all_baselines(
        test_fm["returns"], test_fm["prices"], config
    )

    for name, result in baseline_results.items():
        m = result["metrics"]
        logger.info(f"  {name:20s} | Return: {m['total_return']:7.2%} | Sharpe: {m['sharpe_ratio']:6.3f} | MaxDD: {m['max_drawdown']:7.2%}")

    if args.baselines_only:
        # Save and exit
        table = generate_comparison_table({}, baseline_results)
        table.to_csv(os.path.join(args.save_dir, "baseline_comparison.csv"), index=False)
        logger.info(f"Baseline results saved to {args.save_dir}")
        return

    # =====================================================
    # Step 3: RL Agent Training
    # =====================================================
    logger.info("=" * 60)
    logger.info("STEP 3: RL AGENT TRAINING")
    logger.info("=" * 60)

    algos = [args.algo] if args.algo else config["training"]["algorithms"]
    reward_types = [args.reward]
    agent_results = {}

    for algo_name in algos:
        for reward_type in reward_types:
            experiment_name = f"{algo_name}_{reward_type}"
            logger.info(f"Training {experiment_name}...")

            if args.hpo:
                # Hyperparameter optimization
                logger.info(f"Running Optuna HPO with {args.hpo_trials} trials...")
                study = optuna.create_study(direction="maximize")
                study.optimize(
                    lambda trial: optuna_objective(
                        trial, algo_name,
                        train_fm["features"], train_fm["returns"],
                        train_fm["prices"], train_fm["dates"],
                        val_fm["features"], val_fm["returns"],
                        val_fm["prices"], val_fm["dates"],
                        train_fm["asset_names"], config, reward_type,
                    ),
                    n_trials=args.hpo_trials,
                    show_progress_bar=True,
                )
                best_params = study.best_params
                logger.info(f"Best params: {best_params}")
                logger.info(f"Best Sharpe: {study.best_value:.4f}")

                # Save HPO results
                with open(os.path.join(args.save_dir, f"hpo_{experiment_name}.json"), "w") as f:
                    json.dump({"best_params": best_params, "best_value": study.best_value}, f, indent=2)

                hyperparams = best_params
            else:
                hyperparams = None

            # Train with best (or default) hyperparameters
            model = train_agent(
                algo_name=algo_name,
                train_features=train_fm["features"],
                train_returns=train_fm["returns"],
                train_prices=train_fm["prices"],
                train_dates=train_fm["dates"],
                val_features=val_fm["features"],
                val_returns=val_fm["returns"],
                val_prices=val_fm["prices"],
                val_dates=val_fm["dates"],
                asset_names=train_fm["asset_names"],
                config=config,
                reward_type=reward_type,
                hyperparams=hyperparams,
                save_dir=os.path.join(args.save_dir, experiment_name),
                use_wandb=use_wandb,
            )

            # Backtest on test set
            logger.info(f"Backtesting {experiment_name} on test set...")
            result = backtest_agent(
                model,
                test_fm["features"], test_fm["returns"],
                test_fm["prices"], test_fm["dates"],
                test_fm["asset_names"], config, reward_type,
            )
            agent_results[experiment_name] = result

            m = result["metrics"]
            sharpe, ci_lo, ci_hi = bootstrap_sharpe_ci(result["daily_returns"])
            logger.info(
                f"  {experiment_name}: Return={m['total_return']:.2%}, "
                f"Sharpe={sharpe:.3f} [{ci_lo:.3f}, {ci_hi:.3f}], "
                f"MaxDD={m['max_drawdown']:.2%}"
            )

    # =====================================================
    # Step 4: Comparison and Analysis
    # =====================================================
    logger.info("=" * 60)
    logger.info("STEP 4: COMPARISON AND ANALYSIS")
    logger.info("=" * 60)

    # Comparison table
    table = generate_comparison_table(agent_results, baseline_results)
    print("\n" + table.to_string(index=False))
    table.to_csv(os.path.join(args.save_dir, "full_comparison.csv"), index=False)

    # Statistical significance vs buy-and-hold
    spy_returns = baseline_results["buy_hold_spy"]["daily_returns"]
    logger.info("\nStatistical tests vs. Buy-and-Hold SPY:")
    for name, result in agent_results.items():
        stat, pval = paired_returns_test(result["daily_returns"], spy_returns)
        logger.info(f"  {name}: t={stat:.3f}, p={pval:.4f} {'*' if pval < 0.05 else ''}")

    # Regime analysis
    spy_prices = test_fm["prices"][:, 0]  # SPY is first asset
    logger.info("\nRegime Analysis (Bull/Bear based on SPY 200-day SMA):")
    for name, result in agent_results.items():
        regimes = regime_analysis(result["daily_returns"], spy_prices)
        for regime, stats_dict in regimes.items():
            logger.info(f"  {name} [{regime}]: Sharpe={stats_dict['sharpe']:.3f}, N={stats_dict['n_days']}")

    # Save all results
    results_summary = {
        "agents": {k: v["metrics"] for k, v in agent_results.items()},
        "baselines": {k: v["metrics"] for k, v in baseline_results.items()},
    }
    with open(os.path.join(args.save_dir, "results_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2, default=str)

    logger.info(f"\nAll results saved to {args.save_dir}/")

    if use_wandb:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
