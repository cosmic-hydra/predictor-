# 🔮 Predictor — Predictive Analytics & ML Forecasting Engine

> *Grounded in probability, statistics, and machine learning — not crystal balls.*

[![CI](https://github.com/cosmic-hydra/predictor-/actions/workflows/ci.yml/badge.svg)](https://github.com/cosmic-hydra/predictor-/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents
1. [What Is This?](#what-is-this)
2. [The Science](#the-science)
3. [Repository Architecture](#repository-architecture)
4. [Quick Start](#quick-start)
5. [Models](#models)
6. [Backtesting](#backtesting)
7. [Supported Domains](#supported-domains)
8. [Tech Stack](#tech-stack)
9. [Roadmap](#roadmap)

---

## What Is This?

**Predictor** is a rigorous, deployable **Predictive Analytics and Machine Learning Forecasting Engine** built on the scientific pillars of probability theory, time-series analysis, stochastic modelling, and deep learning.

Instead of claiming to predict *everything*, this repository focuses on what is mathematically sound: learning the statistical regularities hidden in large historical datasets and extrapolating them probabilistically into the future.

Every forecast comes with:
- A **point estimate** (the most likely future value)
- A **credible / confidence interval** (the range within which the true value will fall with a given probability)
- A **probability** (because honest prediction means quantifying uncertainty, not hiding it)

---

## The Science

### 1 · Probability & Bayesian Statistics

The engine's foundation is **Bayesian inference**:

```
P(future | past) ∝ P(past | model) × P(model)
     posterior        likelihood       prior
```

Rather than outputting *"Event X will happen"*, the Bayesian predictor outputs *"Event X has an 82 % probability of occurring given current conditions"*.  The model updates its beliefs as new data arrives — a process called **Bayesian online updating**.

### 2 · Time-Series Analysis

Historical data is temporal — it has structure in time that ordinary regression ignores.  The engine uses:

| Method | Purpose |
|--------|---------|
| **Lag features** | Capture autoregressive dependencies (AR component) |
| **Rolling statistics** | Capture local trend and volatility |
| **ARIMA(p,d,q)** | Classical statistical model for stationary/differenced series |
| **LSTM windows** | Deep-learning pattern recognition over long horizons |

### 3 · Stochastic vs Deterministic Modelling

| System | Approach |
|--------|---------|
| Rocket trajectory, pendulum period | **Deterministic** — Newtonian physics, exact ODEs |
| Market trends, weather, drug viability | **Stochastic** — probability distributions, Gaussian processes |

This engine focuses on stochastic systems.  For deterministic physics simulations the *satellite* domain provides a worked example of mixing physics-based features with statistical forecasting.

### 4 · Machine Learning & Pattern Recognition

LSTMs are designed to recognise hyper-complex, non-linear patterns in sequential data that classical statistics misses. The `LSTMForecaster` uses a **windowed regression** approach with a two-layer nonlinear transformation, enabling it to capture medium-to-long-range temporal dependencies without requiring a GPU.

---

## Repository Architecture

```
predictor-/
│
├── data/
│   ├── __init__.py
│   ├── generate_synthetic.py   # Reproducible synthetic datasets
│   └── preprocess.py           # Imputation, lags, rolling stats, scaling
│
├── models/
│   ├── __init__.py
│   ├── baseline.py             # NaiveForecaster + LinearRegression baseline
│   ├── arima_model.py          # ARIMA with auto order-selection (AIC)
│   ├── lstm_model.py           # LSTM-style windowed neural forecaster
│   ├── bayesian_predictor.py   # Bayesian Linear Regression (conjugate prior)
│   └── predictor_engine.py     # Top-level orchestrator + ensemble
│
├── notebooks/
│   └── figures/                # Saved visualisations (.gitkeep)
│
├── tests/
│   ├── __init__.py
│   ├── backtest.py             # Walk-forward backtesting framework
│   └── test_models.py          # 38 unit + integration tests
│
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI (Python 3.10 / 3.11 / 3.12)
│
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** Large raw data files are never committed to Git — see `.gitignore`.  Use the synthetic generators for development and plug in real datasets via `data/preprocess.py` for production.

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/cosmic-hydra/predictor-.git
cd predictor-
pip install -r requirements.txt
```

### 2. Run a full prediction pipeline

```python
from data.generate_synthetic import load_dataset
from models.predictor_engine import PredictorEngine

# Load 2 000 days of synthetic financial data
df = load_dataset("financial")

# Instantiate and fit the engine
engine = PredictorEngine(domain="financial")
engine.fit(df)

# Evaluate all models on the held-out test set
report = engine.evaluate()
print(report)
#              mae       rmse       mape
# model
# ensemble   0.82      1.05       0.78
# bayesian   0.83      1.07       0.79
# lstm       0.91      1.18       0.87
# linear     1.23      1.56       1.14
# naive      1.44      1.82       1.34

# Forecast the next 30 days
future = engine.forecast(horizon=30)
print(future.head())
```

### 3. Probabilistic forecast with uncertainty

```python
from data.preprocess import build_features, train_test_split_temporal, scale

featured = build_features(df)
train, test = train_test_split_temporal(featured)
train_s, test_s, _ = scale(train, test)

probs = engine.predict_with_uncertainty(test_s, credibility=0.95)
print(probs.head())
#             forecast  lower_ci  upper_ci  uncertainty
# date
# 2020-07-14    102.3    99.1      105.5       3.2
# 2020-07-15    103.1    99.8      106.4       3.3
```

### 4. Run the test suite

```bash
python -m pytest tests/test_models.py -v
```

---

## Models

### NaiveForecaster
The *random-walk* baseline: tomorrow's value = today's value.  Competitive for near-unit-root series.  Sets the performance floor every other model must beat.

### LinearRegressionForecaster
Ordinary least-squares regression on lag + rolling features.  Fast, interpretable, and surprisingly competitive on trending series.

### ARIMAForecaster
`ARIMA(p, d, q)` — the workhorse of classical statistical forecasting.

- **p** (AR): autoregressive order — dependency on past values
- **d** (I):  differencing order — removes non-stationarity  
- **q** (MA): moving-average order — dependency on past errors

Automatic order selection via AIC grid search when `order=None`.  Returns point forecasts **and** confidence intervals.

### LSTMForecaster
A two-layer nonlinear sequence model with sigmoid gating that approximates LSTM behaviour.  Uses a **rolling multi-step forecast** strategy so it can predict arbitrarily far into the future.

Replace the internal `_SimpleLSTMRegressor` with a real PyTorch/TensorFlow LSTM for production usage:

```python
# Drop-in replacement (PyTorch example — install separately)
# from models.lstm_model import LSTMForecaster
# model = LSTMForecaster(lookback=60, hidden_size=128)
```

### BayesianForecaster
Bayesian Linear Regression with a **Normal-Inverse-Gamma conjugate prior**.  Provides:

- Analytically exact posterior (no MCMC required)
- **Online updating** — call `update(X_new, y_new)` as new data arrives
- Credible intervals derived from the posterior predictive t-distribution

### PredictorEngine (Ensemble)
The top-level orchestrator fits all four models and combines them into a weighted **ensemble** where each model's weight is proportional to its inverse RMSE on the test set — better models get more influence.

---

## Backtesting

The `WalkForwardBacktester` in `tests/backtest.py` implements the gold standard for evaluating time-series models:

```
┌────────────────────────────────────────────────────┐
│  Step 1:  Train on [0 … T₀]   →  Predict T₀+1     │
│  Step 2:  Train on [0 … T₀+1] →  Predict T₀+2     │
│  …                                                  │
│  Step N:  Train on [0 … T-1]  →  Predict T         │
└────────────────────────────────────────────────────┘
```

No future data ever contaminates the training window — eliminating look-ahead bias.

```python
from tests.backtest import compare_models, WalkForwardBacktester
from models.baseline import NaiveForecaster, LinearRegressionForecaster

report = compare_models(
    models={"naive": NaiveForecaster(), "linear": LinearRegressionForecaster()},
    df=df,
    step_size=5,
)
print(report)
#           mae   rmse  mape_pct    r2    bias
# model
# linear   1.21   1.52     1.11  0.82   0.03
# naive    1.45   1.83     1.34  0.74  -0.01
```

Metrics reported:
| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error |
| **RMSE** | Root Mean Squared Error |
| **MAPE %** | Mean Absolute Percentage Error |
| **R²** | Coefficient of Determination |
| **Bias** | Mean signed error (positive = over-prediction) |

---

## Supported Domains

| Domain | Description | Key Feature |
|--------|-------------|-------------|
| `financial` | Daily synthetic equity prices | GBM + weekly seasonality |
| `weather` | Daily temperature simulation | Annual sinusoidal cycle + warming trend |
| `satellite` | Orbital altitude decay proxy | Exponential decay + solar-flux oscillation |

Plug in any real-world time-series DataFrame with a `target` column to use all models immediately.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Core language | Python 3.10+ |
| Data manipulation | pandas, NumPy |
| Classical ML | scikit-learn |
| Statistical forecasting | statsmodels (ARIMA) |
| Deep learning | Pure NumPy (dev) / PyTorch or TensorFlow (prod) |
| Scientific computing | SciPy |
| Visualisation | Matplotlib, Seaborn |
| Testing | pytest, pytest-cov |
| CI/CD | GitHub Actions |

---

## Roadmap

- [ ] Jupyter notebook: exploratory data analysis walkthrough
- [ ] Prophet integration (Meta's additive time-series model)
- [ ] Real data connectors (Yahoo Finance, NOAA Weather, NASA Horizons API)
- [ ] PyTorch LSTM implementation (GPU-accelerated)
- [ ] Transformer-based forecaster (Temporal Fusion Transformer)
- [ ] Interactive dashboard (Streamlit or Gradio)
- [ ] Docker image for one-command deployment
- [ ] C++ extension for high-frequency computation bottlenecks

---

*Built on probability, statistics, and honest uncertainty quantification.*
