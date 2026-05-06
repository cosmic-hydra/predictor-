"""
models/baseline.py
------------------
Baseline forecasting models for the Predictor engine.

Two simple baselines are provided to establish a performance floor that
more sophisticated models must beat:

  1. **NaiveForecaster** — predicts tomorrow's value as today's value
     (random-walk / "no-change" baseline).
  2. **LinearRegressionForecaster** — fits an ordinary least-squares
     regression on engineered lag and rolling features.

Both models expose a scikit-learn-style ``fit`` / ``predict`` interface
so they can be used interchangeably with more complex models.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


class NaiveForecaster:
    """Predict the next value as the most recent observed value.

    This "no-change" baseline is competitive for financial and physical
    series that exhibit near-unit-root behaviour.

    Parameters
    ----------
    shift:
        Number of periods to shift the target column to form predictions.
        Default is ``1`` (one-step-ahead forecast).
    """

    def __init__(self, shift: int = 1) -> None:
        self.shift = shift
        self._last_value: Optional[float] = None

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "NaiveForecaster":
        """Record the last observed value from the training set.

        Parameters
        ----------
        df:
            Training DataFrame (time-sorted, ascending).
        target_col:
            Name of the target column.

        Returns
        -------
        NaiveForecaster
            ``self`` (fluent interface).
        """
        self._last_value = float(df[target_col].iloc[-1])
        return self

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray:
        """Return naive predictions for the rows in *df*.

        Each prediction is the value observed ``shift`` periods earlier.

        Parameters
        ----------
        df:
            DataFrame whose index aligns with the series being predicted.
        target_col:
            Name of the target column in *df*.

        Returns
        -------
        np.ndarray
            Array of predictions of length ``len(df)``.
        """
        shifted = df[target_col].shift(self.shift)
        # Fill the first `shift` NaN values with the last training value.
        shifted = shifted.fillna(self._last_value if self._last_value is not None else 0.0)
        return shifted.to_numpy()


class LinearRegressionForecaster:
    """Ordinary least-squares regression forecaster using lag features.

    The model treats the problem as a supervised regression task where
    the input matrix *X* consists of lagged values of the target and any
    additional feature columns present in the DataFrame.

    Parameters
    ----------
    feature_cols:
        List of column names to use as model inputs.  If ``None``, all
        columns except ``target_col`` are used.
    """

    def __init__(self, feature_cols: Optional[list] = None) -> None:
        self.feature_cols = feature_cols
        self._model = LinearRegression()
        self._fitted = False

    def _get_X(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        if self.feature_cols is not None:
            return df[self.feature_cols]
        return df.drop(columns=[target_col])

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "LinearRegressionForecaster":
        """Fit the linear regression on *df*.

        Parameters
        ----------
        df:
            Training DataFrame with feature columns and a target column.
        target_col:
            Name of the target column.

        Returns
        -------
        LinearRegressionForecaster
            ``self``.
        """
        X = self._get_X(df, target_col)
        y = df[target_col]
        self._model.fit(X, y)
        self._fitted = True
        self._target_col = target_col
        return self

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray:
        """Return predictions for each row of *df*.

        Parameters
        ----------
        df:
            DataFrame with the same feature columns used during ``fit``.
        target_col:
            Name of the target column (used only to exclude it from *X*).

        Returns
        -------
        np.ndarray
            Predicted values of length ``len(df)``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._get_X(df, target_col)
        return self._model.predict(X)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute common regression metrics.

    Parameters
    ----------
    y_true:
        Ground-truth target values.
    y_pred:
        Model predictions.

    Returns
    -------
    dict
        Dictionary with keys ``mae``, ``rmse``, and ``mape``.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    # Mean Absolute Percentage Error — guard against zero division
    non_zero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100)
        if non_zero.any()
        else float("nan")
    )
    return {"mae": mae, "rmse": rmse, "mape": mape}
