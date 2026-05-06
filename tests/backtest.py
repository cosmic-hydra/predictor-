"""
tests/backtest.py
-----------------
Backtesting framework for the Predictor forecasting engine.

Backtesting answers the fundamental question:
"If I had used this model N years ago, how accurately would it have
predicted what *actually* happened?"

The ``WalkForwardBacktester`` implements **walk-forward validation**, the
gold standard for time-series model evaluation:

  1. Train on an initial window of data.
  2. Forecast one (or more) steps ahead.
  3. Advance the window by one step, incorporate the new truth value.
  4. Repeat until the end of the series.

This avoids look-ahead bias — the model never trains on data it is
being asked to predict.

Usage
~~~~~
    >>> from data.generate_synthetic import load_dataset
    >>> from models.baseline import NaiveForecaster
    >>> from tests.backtest import WalkForwardBacktester

    >>> df = load_dataset("weather")
    >>> model = NaiveForecaster()
    >>> bt = WalkForwardBacktester(model, initial_train_ratio=0.7)
    >>> report = bt.run(df)
    >>> print(report.summary())
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class ForecastModel(Protocol):
    """Structural interface every Predictor model must satisfy."""

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "ForecastModel": ...

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray: ...


@dataclass
class BacktestReport:
    """Container for backtesting results.

    Attributes
    ----------
    predictions:
        Series of model predictions indexed identically to *actuals*.
    actuals:
        Series of true observed values.
    elapsed_seconds:
        Wall-clock time taken to run the backtest.
    model_name:
        Human-readable name of the model under test.
    """

    predictions: pd.Series
    actuals: pd.Series
    elapsed_seconds: float
    model_name: str = "unknown"
    _metrics: dict = field(default_factory=dict, repr=False)

    def summary(self) -> pd.Series:
        """Compute and return a :class:`pd.Series` of regression metrics.

        Metrics computed
        ~~~~~~~~~~~~~~~~
        * **MAE**  — Mean Absolute Error
        * **RMSE** — Root Mean Squared Error
        * **MAPE** — Mean Absolute Percentage Error (%)
        * **R²**   — Coefficient of Determination
        * **Bias** — Mean signed error (positive = over-prediction)
        """
        y_true = self.actuals.to_numpy()
        y_pred = self.predictions.to_numpy()

        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        non_zero = y_true != 0
        mape = (
            float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100)
            if non_zero.any()
            else float("nan")
        )
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")
        bias = float(np.mean(y_pred - y_true))

        self._metrics = dict(mae=mae, rmse=rmse, mape=mape, r2=r2, bias=bias)
        return pd.Series(
            {
                "model": self.model_name,
                "n_predictions": len(y_true),
                "mae": mae,
                "rmse": rmse,
                "mape_pct": mape,
                "r2": r2,
                "bias": bias,
                "elapsed_s": self.elapsed_seconds,
            }
        )


class WalkForwardBacktester:
    """Walk-forward backtesting with a fixed or expanding training window.

    Parameters
    ----------
    model:
        Any object implementing :class:`ForecastModel` (``fit`` +
        ``predict`` methods).
    initial_train_ratio:
        Fraction of data used for the initial training window.
    step_size:
        Number of periods to advance between successive re-fits.
        Larger values speed up backtesting at the cost of granularity.
    target_col:
        Name of the target column in the input DataFrame.
    expanding_window:
        If ``True``, the training window grows with each step
        (recommended).  If ``False``, a fixed-size rolling window is
        used instead.
    """

    def __init__(
        self,
        model: ForecastModel,
        initial_train_ratio: float = 0.7,
        step_size: int = 1,
        target_col: str = "target",
        expanding_window: bool = True,
    ) -> None:
        self.model = model
        self.initial_train_ratio = initial_train_ratio
        self.step_size = step_size
        self.target_col = target_col
        self.expanding_window = expanding_window

    def run(self, df: pd.DataFrame) -> BacktestReport:
        """Execute walk-forward backtest over *df*.

        Parameters
        ----------
        df:
            Full time-series DataFrame (sorted ascending).

        Returns
        -------
        BacktestReport
            Contains predictions, actuals, and elapsed time.
        """
        n = len(df)
        init_n = int(n * self.initial_train_ratio)

        if init_n < 2:
            raise ValueError(
                f"initial_train_ratio={self.initial_train_ratio} leaves fewer than "
                "2 training samples.  Use a larger ratio or a longer series."
            )

        all_preds = []
        all_actuals = []
        all_index = []

        start_time = time.perf_counter()

        train_start = 0
        test_start = init_n

        while test_start < n:
            test_end = min(test_start + self.step_size, n)

            train_df = df.iloc[train_start:test_start]
            test_df = df.iloc[test_start:test_end]

            try:
                self.model.fit(train_df, target_col=self.target_col)
                preds = self.model.predict(test_df, target_col=self.target_col)
            except Exception:
                # Skip steps where fitting / predicting fails (e.g. too few
                # samples for a given ARIMA order).
                preds = np.full(len(test_df), float("nan"))

            all_preds.extend(preds.tolist())
            all_actuals.extend(test_df[self.target_col].tolist())
            all_index.extend(test_df.index.tolist())

            if self.expanding_window:
                test_start = test_end
            else:
                train_start += self.step_size
                test_start = test_end

        elapsed = time.perf_counter() - start_time

        model_name = type(self.model).__name__
        return BacktestReport(
            predictions=pd.Series(all_preds, index=all_index, name="prediction"),
            actuals=pd.Series(all_actuals, index=all_index, name="actual"),
            elapsed_seconds=elapsed,
            model_name=model_name,
        )


def compare_models(
    models: dict,
    df: pd.DataFrame,
    initial_train_ratio: float = 0.7,
    step_size: int = 5,
    target_col: str = "target",
) -> pd.DataFrame:
    """Run walk-forward backtests for multiple models and compare results.

    Parameters
    ----------
    models:
        Mapping of ``{name: model_instance}``.
    df:
        Full time-series DataFrame.
    initial_train_ratio:
        Forwarded to :class:`WalkForwardBacktester`.
    step_size:
        Forwarded to :class:`WalkForwardBacktester`.
    target_col:
        Name of the target column.

    Returns
    -------
    pd.DataFrame
        One row per model with evaluation metrics, sorted by RMSE.
    """
    rows = []
    for name, model in models.items():
        bt = WalkForwardBacktester(
            model,
            initial_train_ratio=initial_train_ratio,
            step_size=step_size,
            target_col=target_col,
        )
        report = bt.run(df)
        summary = report.summary()
        summary["model"] = name
        rows.append(summary)

    return pd.DataFrame(rows).set_index("model").sort_values("rmse")
