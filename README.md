# RL Portfolio Optimization

Deep reinforcement learning for multi-asset portfolio management, benchmarked against classical allocation strategies on a diversified ETF universe.

## Results

PPO with the differential Sharpe reward achieves an out-of-sample Sharpe ratio of **2.92** (95% CI: 1.61, 4.26) on a 2.5-year test period, compared to 1.35 for risk parity, 1.34 for mean-variance, and 1.24 for buy-and-hold SPY. The agent learns to dynamically allocate across 10 ETFs spanning equities, bonds, commodities, and real estate, with realistic transaction costs (5 bps) and a 40% single-asset weight cap.

| Strategy | Sharpe | Ann. Return | Max DD | Transaction Costs |
|---|---|---|---|---|
| **PPO (diff. Sharpe)** | **2.92** | **29.3%** | **-8.6%** | $79,190 |
| PPO (log return) | 2.55 | 24.9% | -8.5% | $58,429 |
| SAC (diff. Sharpe) | 2.22 | 22.5% | -10.4% | $46,688 |
| TD3 (diff. Sharpe) | 2.02 | 18.0% | -8.5% | $31,315 |
| Risk Parity | 1.35 | 12.5% | -9.1% | $593 |
| Mean-Variance | 1.34 | 17.9% | -12.0% | $9,868 |
| Equal Weight | 1.31 | 14.1% | -11.4% | $374 |
| Buy & Hold SPY | 1.24 | 19.6% | -18.8% | $866 |

Full results including bootstrap confidence intervals, regime analysis, and pairwise significance tests are in `notebooks/analysis.ipynb`.

### Honest Caveats

The test period (July 2023 to December 2025) was predominantly a bull market, which naturally favors momentum-tilted strategies. The PPO agent does not achieve statistical significance against buy-and-hold SPY (p=0.107), which is unsurprising given SPY's strong performance during this window. Out-of-sample Sharpe ratios above 2.0 on liquid instruments should be interpreted with caution; the agent's edge may partially reflect the favorable test regime rather than a durable alpha source. The regime analysis confirms this: bull market Sharpe of 3.97 drops to 0.47 in bear markets.

## Architecture

### Environment

A custom Gymnasium environment (`src/environment.py`) simulates daily portfolio management:

- **State space:** 86-dimensional vector comprising 7 technical features per asset (RSI, MACD, MACD signal, Bollinger width, SMA crossover, drawdown, log returns), current portfolio weights (11, including cash), and 5 portfolio state variables (normalized value, P&L, drawdown, time fraction, days remaining).
- **Action space:** Continuous 10-dimensional vector passed through softmax with a cash logit fixed at zero. Max weight clipping at 40% followed by renormalization ensures constraint satisfaction.
- **Transitions:** Portfolio value updates use log returns. Weights drift with market prices between rebalances. Transaction costs are proportional (5 bps on turnover).

### Reward Functions

Three reward formulations, compared across all algorithms:

1. **Differential Sharpe ratio** (Moody & Saffell, 2001): Online, recursive estimate of the Sharpe gradient using exponential moving averages of returns and squared returns. Captures both return and risk in a single step-level signal without requiring episode-level computation.

2. **Log return:** Raw portfolio log return scaled by 100. Simple and direct, but risk-agnostic.

3. **Risk-adjusted:** Return minus quadratic drawdown penalty minus linear turnover penalty. The quadratic term makes the agent increasingly averse to deeper drawdowns.

All reward types receive universal turnover and concentration penalties (applied in the environment, not the reward function). The raw return signal is clipped to [-1, 1] before penalties are subtracted, ensuring that cost terms always affect the gradient rather than being absorbed by large positive returns.

### Reward Hacking Mitigation

Early experiments produced a Sharpe of 10.75, which was clearly unrealistic. Diagnosis revealed three compounding issues:

1. **Unbounded policy standard deviation.** PPO's learned action std grew from 1.0 to 2.58 over 500K steps, allowing increasingly extreme directional bets. On a bull market training window, larger bets yielded higher returns, creating a positive feedback loop. Fix: a `StdClampCallback` that enforces `log_std ∈ [-2.0, -0.5]` after every gradient step, bounding the action std to [0.14, 0.61].

2. **Penalty-blind reward normalization.** Clipping the composite reward (return minus penalties) to [-1, 1] made penalties invisible whenever the raw return exceeded 1.0. The agent saw identical reward regardless of turnover. Fix: clip the raw return signal first, then subtract penalties, so cost terms always reduce the reward.

3. **Missing cost terms on differential Sharpe.** The turnover penalty was only applied to the `risk_adjusted` reward type, leaving the differential Sharpe agent free to churn the portfolio without friction in the reward signal. Fix: universal penalty application across all reward types.

These fixes reduced the Sharpe from 10.75 to 2.92, bringing it into a credible range while still demonstrating meaningful improvement over classical baselines.

### Algorithms

Four Stable-Baselines3 algorithms compared:

- **PPO** (Proximal Policy Optimization): On-policy, clipped surrogate objective. Best performer. Receives `StdClampCallback` and `log_std_init = -1.0` to prevent action distribution blowup.
- **SAC** (Soft Actor-Critic): Off-policy, entropy-regularized. Second best. Uses automatic entropy tuning.
- **TD3** (Twin Delayed DDPG): Off-policy, deterministic policy with target smoothing. Competitive but lower Sharpe.
- **A2C** (Advantage Actor-Critic): On-policy, synchronous. Underperforms; likely needs more steps or different hyperparameters for this environment.

## Asset Universe

| Ticker | Asset Class | Role |
|---|---|---|
| SPY | US Large Cap Equity | Market benchmark |
| QQQ | US Tech Equity | Growth/momentum exposure |
| IWM | US Small Cap Equity | Size factor |
| EFA | International Developed | Geographic diversification |
| EEM | Emerging Markets | EM exposure |
| AGG | US Aggregate Bond | Fixed income, risk-off |
| TLT | Long-Term Treasury | Duration, flight-to-safety |
| GLD | Gold | Inflation hedge, tail risk |
| VNQ | US Real Estate | Alternative, yield |
| DBC | Commodities | Inflation, cycle diversification |

Data sourced from Yahoo Finance via `yfinance`. Training period: January 2006 to December 2021. Validation: January 2022 to June 2023. Test: July 2023 to December 2025.

## Project Structure

```
rl-portfolio-optimization/
├── configs/
│   └── default.yaml           # All hyperparameters and experiment config
├── notebooks/
│   └── analysis.ipynb         # Full pipeline: data, training, evaluation, plots
├── scripts/
│   └── run_experiment.py      # CLI runner: training, HPO, baselines, evaluation
├── src/
│   ├── __init__.py
│   ├── data.py                # Data download, splitting, preparation
│   ├── features.py            # Technical indicator computation, rolling z-score normalization
│   ├── environment.py         # Gymnasium environment with reward hacking fixes
│   ├── rewards.py             # Three reward function implementations
│   ├── baselines.py           # Classical portfolio strategies (MVO, risk parity, etc.)
│   ├── train.py               # Training pipeline with StdClampCallback
│   └── evaluation.py          # Backtesting, bootstrap CIs, regime analysis
├── tests/
│   └── test_environment.py    # Environment validation tests
├── results/                   # Plots and comparison CSVs (model checkpoints gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
git clone https://github.com/kherarudransh-oss/rl-portfolio-optimization.git
cd rl-portfolio-optimization
conda create -n rl_portfolio python=3.10 -y
conda activate rl_portfolio
pip install -r requirements.txt
```

### Training

Run the full pipeline in `notebooks/analysis.ipynb`, or use the CLI:

```bash
# Full pipeline: all algorithms, baselines, evaluation
python scripts/run_experiment.py

# Single algorithm
python scripts/run_experiment.py --algo PPO --reward differential_sharpe

# Hyperparameter optimization with Optuna
python scripts/run_experiment.py --algo PPO --hpo --hpo-trials 100

# Baselines only (no RL training)
python scripts/run_experiment.py --baselines-only
```

Or call the training API directly:

```python
from src.data import prepare_data
from src.features import build_feature_matrix
from src.train import train_agent
import yaml

with open('configs/default.yaml') as f:
    config = yaml.safe_load(f)

data = prepare_data(config)
train_fm = build_feature_matrix(data['train_prices'])
val_fm = build_feature_matrix(data['val_prices'])

model = train_agent(
    algo_name='PPO',
    train_features=train_fm['features'],
    train_returns=train_fm['returns'],
    train_prices=train_fm['prices'],
    train_dates=train_fm['dates'],
    val_features=val_fm['features'],
    val_returns=val_fm['returns'],
    val_prices=val_fm['prices'],
    val_dates=val_fm['dates'],
    asset_names=train_fm['asset_names'],
    config=config,
    reward_type='differential_sharpe',
)
```

GPU training on Colab Pro with CUDA takes approximately 20 minutes for PPO (500K steps) and 2 hours for SAC/TD3 (500K steps).

## Technical Details

### Feature Engineering

Seven features per asset, computed with no lookahead bias:

- **RSI(14):** Normalized to [0, 1].
- **MACD and MACD signal:** Normalized by price for cross-asset comparability.
- **Bollinger Band width(20):** Volatility proxy.
- **SMA crossover(20, 50):** Binary trend indicator.
- **Drawdown from peak:** Current distance from running maximum.
- **Log returns:** Daily.

All features are normalized using a rolling 30-day z-score (mean and standard deviation computed only on the trailing window), then clipped to [-5, 5]. This prevents lookahead bias that would arise from global normalization.

### Concentration Penalty

Portfolio concentration is penalized using the normalized Herfindahl-Hirschman Index (HHI):

```
HHI_norm = (HHI - 1/N) / (1 - 1/N)
```

This equals 0 for equal weight and 1 for full concentration in a single asset. The penalty discourages the agent from piling into QQQ during momentum regimes, promoting genuine diversification rather than disguised single-stock bets.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Stable-Baselines3 2.3.2
- Gymnasium 0.29.1
- NumPy, Pandas, SciPy, Matplotlib, Seaborn
- yfinance (data download)
- Optional: Weights & Biases (experiment tracking), Optuna (HPO)

## References

- Moody, J. & Saffell, M. (2001). "Learning to Trade via Direct Reinforcement." IEEE Transactions on Neural Networks, 12(4), 875-889.
- Schulman, J. et al. (2017). "Proximal Policy Optimization Algorithms." arXiv:1707.06347.
- Haarnoja, T. et al. (2018). "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor." ICML 2018.
- Jiang, Z. et al. (2017). "A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem." arXiv:1706.10059.

## License

MIT
