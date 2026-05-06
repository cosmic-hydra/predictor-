"""
models/arima_model.py
---------------------
ARIMA-based time-series forecasting model for the Predictor engine.

AutoRegressive Integrated Moving Average (ARIMA) is a classical
statistical method for univariate time-series forecasting.  It captures:

  * **AR (p)** — linear dependence on the previous *p* values.
  * **I  (d)** — differencing order to make the series stationary.
  * **MA (q)** — dependence on the previous *q* forecast errors.

This module wraps ``statsmodels.tsa.arima.model.ARIMA`` and exposes the
same ``fit`` / ``predict`` interface used by all Predictor models.

Auto-order selection
~~~~~~~~~~~~~~~~~~~~
When ``order=None`` a lightweight grid search over a small parameter
space is performed using AIC as the selection criterion.  This is **not**
a full auto-ARIMA (which is computationally expensive) but provides a
sensible default for typical financial and weather series.
"""

from __future__ import annotations

import warnings
from itertools import product
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    _STATSMODELS_AVAILABLE = True
except ImportError:
    _STATSMODELS_AVAILABLE = False


_AUTO_P_RANGE = range(0, 3)   # AR order search space
_AUTO_D_RANGE = range(0, 2)   # differencing order
_AUTO_Q_RANGE = range(0, 3)   # MA order search space


def _select_order(series: pd.Series, max_iter: int = 50) -> Tuple[int, int, int]:
    """Grid-search ARIMA(p, d, q) order minimising AIC.

    Only a small subset of orders is evaluated to keep runtime short.

    Parameters
    ----------
    series:
        Univariate time series (1-D, no NaN).
    max_iter:
        Maximum ARIMA fitting iterations per candidate.

    Returns
    -------
    Tuple[int, int, int]
        ``(p, d, q)`` triple with the lowest AIC.
    """
    best_aic = np.inf
    best_order = (1, 1, 0)
    for p, d, q in product(_AUTO_P_RANGE, _AUTO_D_RANGE, _AUTO_Q_RANGE):
        if p == 0 and q == 0:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = ARIMA(series, order=(p, d, q)).fit(
                    method_kwargs={"maxiter": max_iter}
                )
            if result.aic < best_aic:
                best_aic = result.aic
                best_order = (p, d, q)
        except Exception:
            continue
    return best_order


class ARIMAForecaster:
    """ARIMA forecaster with optional automatic order selection.

    Parameters
    ----------
    order:
        ``(p, d, q)`` tuple.  If ``None``, order is selected
        automatically via AIC grid search on the training series.
    """

    def __init__(self, order: Optional[Tuple[int, int, int]] = None) -> None:
        if not _STATSMODELS_AVAILABLE:
            raise ImportError(
                "statsmodels is required for ARIMAForecaster.  "
                "Install it with:  pip install statsmodels"
            )
        self.order = order
        self._fitted_model = None
        self._fitted_order: Optional[Tuple[int, int, int]] = None

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "ARIMAForecaster":
        """Fit the ARIMA model on the training series.

        Parameters
        ----------
        df:
            Training DataFrame.  Only *target_col* is used.
        target_col:
            Name of the univariate target column.

        Returns
        -------
        ARIMAForecaster
            ``self``.
        """
        series = df[target_col].dropna()
        if self.order is None:
            self._fitted_order = _select_order(series)
        else:
            self._fitted_order = self.order

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self._fitted_model = ARIMA(series, order=self._fitted_order).fit()
        return self

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray:
        """Generate in-sample / out-of-sample forecasts.

        The method requests forecasts for ``len(df)`` steps starting
        immediately after the last training observation.

        Parameters
        ----------
        df:
            DataFrame whose length determines how many steps to forecast.
        target_col:
            Unused — present for API compatibility.

        Returns
        -------
        np.ndarray
            Array of ``len(df)`` point forecasts.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        if self._fitted_model is None:
            raise RuntimeError("Call fit() before predict().")
        n_steps = len(df)
        forecast = self._fitted_model.forecast(steps=n_steps)
        return np.asarray(forecast)

    def predict_with_confidence(
        self, df: pd.DataFrame, alpha: float = 0.05
    ) -> pd.DataFrame:
        """Forecast with confidence intervals.

        Parameters
        ----------
        df:
            DataFrame whose length determines forecast horizon.
        alpha:
            Significance level; ``0.05`` gives 95 % intervals.

        Returns
        -------
        pd.DataFrame
            Columns: ``forecast``, ``lower_ci``, ``upper_ci``.
        """
        if self._fitted_model is None:
            raise RuntimeError("Call fit() before predict_with_confidence().")
        n_steps = len(df)
        result = self._fitted_model.get_forecast(steps=n_steps)
        summary = result.summary_frame(alpha=alpha)
        return pd.DataFrame(
            {
                "forecast": summary["mean"].values,
                "lower_ci": summary["mean_ci_lower"].values,
                "upper_ci": summary["mean_ci_upper"].values,
            },
            index=df.index,
        )

    @property
    def fitted_order(self) -> Optional[Tuple[int, int, int]]:
        """Return the ``(p, d, q)`` order used after fitting."""
        return self._fitted_order
