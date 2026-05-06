"""
data/generate_synthetic.py
--------------------------
Generates synthetic multivariate time-series datasets used for local
development and backtesting when real-world data sources are unavailable.

Three built-in scenarios are provided:

  - "financial"  : daily close-price simulation (trend + seasonality + noise)
  - "weather"    : daily temperature simulation (annual cycle + noise)
  - "satellite"  : orbital-decay proxy (exponential decay + noise)

All generators return a pandas DataFrame indexed by date with one or
more numeric feature columns plus a ``target`` column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _date_index(n_periods: int, freq: str = "D", start: str = "2015-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start=start, periods=n_periods, freq=freq)


def generate_financial(
    n_periods: int = 2000,
    seed: int = 42,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Simulate a synthetic daily financial close-price series.

    The price follows a geometric Brownian motion augmented with a mild
    long-term upward drift and a weekly seasonal pattern.

    Parameters
    ----------
    n_periods:
        Number of daily observations.
    seed:
        NumPy random seed for reproducibility.
    start:
        ISO-8601 start date string.

    Returns
    -------
    pd.DataFrame
        Columns: ``open``, ``high``, ``low``, ``volume``, ``target``
        (target = next-day close).
    """
    rng = np.random.default_rng(seed)
    mu = 0.0003          # daily drift
    sigma = 0.015        # daily volatility
    s0 = 100.0

    log_returns = rng.normal(mu, sigma, n_periods)
    close = s0 * np.exp(np.cumsum(log_returns))

    weekly_season = 0.5 * np.sin(2 * np.pi * np.arange(n_periods) / 5)
    close = close + weekly_season

    noise = rng.normal(0, 0.3, n_periods)
    high = close + np.abs(noise)
    low = close - np.abs(noise)
    open_ = close + rng.normal(0, 0.2, n_periods)
    volume = rng.integers(500_000, 5_000_000, n_periods).astype(float)

    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "volume": volume, "target": close},
        index=_date_index(n_periods, start=start),
    )
    df.index.name = "date"
    return df


def generate_weather(
    n_periods: int = 2000,
    seed: int = 7,
    start: str = "2015-01-01",
) -> pd.DataFrame:
    """Simulate a synthetic daily temperature time series.

    Combines a sinusoidal annual cycle (mimicking seasons) with a slow
    warming trend and Gaussian measurement noise.

    Parameters
    ----------
    n_periods:
        Number of daily observations.
    seed:
        NumPy random seed for reproducibility.
    start:
        ISO-8601 start date string.

    Returns
    -------
    pd.DataFrame
        Columns: ``humidity``, ``pressure``, ``wind_speed``, ``target``
        (target = next-day temperature in °C).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_periods)

    annual_cycle = 15 * np.sin(2 * np.pi * t / 365.25 - np.pi / 2)
    trend = 0.001 * t          # +0.1 °C per ~100 days
    noise = rng.normal(0, 1.5, n_periods)
    temp = 12 + annual_cycle + trend + noise

    humidity = 60 + 20 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 5, n_periods)
    humidity = np.clip(humidity, 10, 100)
    pressure = 1013 + 5 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 2, n_periods)
    wind_speed = np.abs(rng.normal(15, 5, n_periods))

    df = pd.DataFrame(
        {
            "humidity": humidity,
            "pressure": pressure,
            "wind_speed": wind_speed,
            "target": temp,
        },
        index=_date_index(n_periods, start=start),
    )
    df.index.name = "date"
    return df


def generate_satellite(
    n_periods: int = 1460,
    seed: int = 21,
    start: str = "2020-01-01",
) -> pd.DataFrame:
    """Simulate a synthetic satellite orbital-decay proxy time series.

    Models the gradual decay in orbital altitude as a damped exponential
    function with superimposed solar-flux-driven oscillations and noise.

    Parameters
    ----------
    n_periods:
        Number of daily observations.
    seed:
        NumPy random seed for reproducibility.
    start:
        ISO-8601 start date string.

    Returns
    -------
    pd.DataFrame
        Columns: ``solar_flux``, ``atmospheric_density``, ``target``
        (target = orbital altitude in km).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_periods)

    altitude = 400 * np.exp(-0.0003 * t) + 200
    solar_cycle = 5 * np.sin(2 * np.pi * t / 365.25 * 11)   # ~11-year solar cycle (compressed)
    altitude = altitude + solar_cycle + rng.normal(0, 0.5, n_periods)

    solar_flux = 100 + 30 * np.sin(2 * np.pi * t / 365.25) + rng.normal(0, 5, n_periods)
    atm_density = 1e-10 * np.exp(-(altitude - 300) / 50) * (1 + rng.normal(0, 0.05, n_periods))

    df = pd.DataFrame(
        {
            "solar_flux": solar_flux,
            "atmospheric_density": atm_density,
            "target": altitude,
        },
        index=_date_index(n_periods, start=start),
    )
    df.index.name = "date"
    return df


GENERATORS = {
    "financial": generate_financial,
    "weather": generate_weather,
    "satellite": generate_satellite,
}


def load_dataset(domain: str = "financial", **kwargs) -> pd.DataFrame:
    """Return a synthetic dataset for the requested *domain*.

    Parameters
    ----------
    domain:
        One of ``"financial"``, ``"weather"``, or ``"satellite"``.
    **kwargs:
        Forwarded to the underlying generator function.

    Raises
    ------
    ValueError
        If *domain* is not recognised.
    """
    if domain not in GENERATORS:
        raise ValueError(
            f"Unknown domain '{domain}'. Valid options: {list(GENERATORS)}"
        )
    return GENERATORS[domain](**kwargs)
