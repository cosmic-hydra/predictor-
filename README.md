# 🚀 Catalyst: Algorithmic Alpha & Risk Orchestration Engine

> **Catalyst** is an elite, high-performance quantitative trading engine designed for market microstructure analysis, regime-aware alpha generation, and institutional-grade risk orchestration.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🏛 Architecture: The Catalyst Framework

Catalyst follows a modular "orchestration" design, separating data ingestion, mathematical feature engineering, stochastic modeling, and neural execution.

```mermaid
graph TD
    A[L2 Data Ingestion] --> B[ArcticDB Tick Store]
    A --> C[Mathematics Engine]
    C -->|Microprice/OBI| D[Stochastic Engine]
    C -->|Fractals| D
    D -->|Regime State| E[Neural Engine]
    E -->|Autoformer Forecast| F[DDPG RL Agent]
    F -->|Position Sizing| G[Risk Orchestrator]
    G -->|CVaR/Vol Target| H[Execution API]
```

---

## 🔬 Mathematical Foundations

### 1. Market Microstructure: The Microprice ($P^*$)

Standard mid-price fails to capture the information asymmetry in the order book. We utilize the **Microprice**, which weights prices by their opposite side liquidity:

$$P^* = \frac{P_{bid} S_{ask} + P_{ask} S_{bid}}{S_{bid} + S_{ask}}$$

Where:
- $P_{bid}, P_{ask}$ are the best bid/ask prices.
- $S_{bid}, S_{ask}$ are the sizes at the best bid/ask.

The **Order Book Imbalance (OBI)** is defined as:
$$\rho = \frac{S_{bid} - S_{ask}}{S_{bid} + S_{ask}}, \quad \rho \in [-1, 1]$$

### 2. Stochastic Regime Detection (HMM)

Market states are modeled as a Hidden Markov Model (HMM) where the true state $S_t$ is latent:

$$P(S_t | S_{t-1}) = \begin{pmatrix} p_{11} & p_{12} \\ p_{21} & p_{22} \end{pmatrix}$$

Transitions between regimes (e.g., Mean-Reverting vs. Trending) are governed by the transition matrix $A$, where $a_{ij} = P(S_t = j | S_{t-1} = i)$.

### 3. Fractal Analysis: Hurst Exponent ($H$)

To quantify the long-term memory of time series, we compute the Hurst Exponent:
- $H < 0.5$: Anti-persistent (Mean-reverting)
- $H = 0.5$: Brownian Motion (Random walk)
- $H > 0.5$: Persistent (Trending)

---

## 🧠 Neural Engine

### Autoformer: Long-Sequence Forecasting
Utilizing the **Auto-Correlation mechanism** instead of standard self-attention to discover period-based dependencies and aggregate similar sub-series.

### DDPG RL Agent
A **Deep Deterministic Policy Gradient** agent manages continuous action spaces for optimal position sizing, reward-weighted by Risk-Adjusted Returns (Sharpe/Sortino).

---

## 🛡 Institutional Risk Management

### Conditional Value at Risk (CVaR)
Unlike VaR, CVaR (Expected Shortfall) accounts for tail risk:
$$\text{CVaR}_\alpha(X) = E[X | X \le \text{VaR}_\alpha(X)]$$

### Volatility Targeting
Dynamic exposure adjustment based on realized volatility $\sigma_t$:
$$w_t = \frac{\sigma_{target}}{\sigma_{realized}}$$

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Core** | Python 3.10+, Numba (JIT) |
| **Persistence** | ArcticDB (LMDB/S3) |
| **ML/RL** | PyTorch, Stable-Baselines3, hmmlearn |
| **Real-time** | Asyncio, WebSockets |
| **Interface** | Streamlit |
| **Ops** | Docker, Docker-Compose |

---

## 🚀 Quick Start

### 1. Clone & Initialize
```bash
git clone https://github.com/cosmic-hydra/predictor-.git
cd predictor-
```

### 2. Environment Setup
```bash
pip install -r requirements.txt
```

### 3. Run the Dashboard
```bash
streamlit run interface/dashboard.py
```

### 4. Deploy with Docker
```bash
docker-compose up --build
```

---

*Engineered for Alpha. Optimized for Risk.*
