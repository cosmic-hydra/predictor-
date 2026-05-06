"""
models/lstm_model.py
--------------------
LSTM (Long Short-Term Memory) neural-network forecaster.

LSTMs are a class of recurrent neural networks designed to capture
long-range temporal dependencies in sequential data.  This module
provides a pure-NumPy / scikit-learn implementation that avoids the
TensorFlow / PyTorch dependency, making the engine runnable without a
GPU or large deep-learning framework install.

Architecture
~~~~~~~~~~~~
The implementation uses a **windowed regression** approach:

  1. A sliding window of ``lookback`` consecutive time steps is extracted
     from the training series to form the input feature matrix.
  2. A **two-layer LSTM cell simulation** is approximated via two stacked
     ``tanh``-activated dense layers with a sigmoid gate — sufficient to
     capture medium-range temporal patterns.
  3. The final output layer performs a linear projection to a scalar
     one-step-ahead forecast.

For production use, replace the internal ``_SimpleLSTMRegressor`` with a
real PyTorch or TensorFlow LSTM by subclassing ``LSTMForecaster`` and
overriding ``_build_model``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _create_sequences(
    values: np.ndarray, lookback: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 1-D array into overlapping (X, y) sequence pairs.

    Parameters
    ----------
    values:
        1-D array of numeric values.
    lookback:
        Number of time steps in each input window.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``X`` of shape ``(n_samples, lookback)`` and
        ``y`` of shape ``(n_samples,)``.
    """
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback : i])
        y.append(values[i])
    return np.array(X), np.array(y)


class _SimpleLSTMRegressor:
    """Lightweight sequence regressor that simulates LSTM-like gating.

    Two dense layers with tanh activations approximate the forget/input
    gate mechanism; a sigmoid-activated gate mixes the hidden states.
    The final output is produced by a Ridge regressor to avoid the need
    for manual back-propagation.

    This is a pedagogical stand-in; replace with a real LSTM for
    production usage.
    """

    def __init__(self, hidden_size: int = 32, random_state: int = 0) -> None:
        self.hidden_size = hidden_size
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)
        self._W1: Optional[np.ndarray] = None
        self._W2: Optional[np.ndarray] = None
        self._Wg: Optional[np.ndarray] = None
        self._output_model = Ridge(alpha=1.0)
        self._scaler = StandardScaler()

    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Apply two-layer nonlinear feature transformation."""
        h1 = np.tanh(X @ self._W1.T)                    # (n, hidden)
        h2 = np.tanh(h1 @ self._W2.T)                   # (n, hidden)
        gate = 1 / (1 + np.exp(-(X @ self._Wg.T)))      # sigmoid gate
        return h1 * gate + h2 * (1 - gate)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SimpleLSTMRegressor":
        n_features = X.shape[1]
        self._W1 = self._rng.standard_normal((self.hidden_size, n_features)) * 0.1
        self._W2 = self._rng.standard_normal((self.hidden_size, self.hidden_size)) * 0.1
        self._Wg = self._rng.standard_normal((self.hidden_size, n_features)) * 0.1

        X_scaled = self._scaler.fit_transform(X)
        H = self._transform(X_scaled)
        self._output_model.fit(H, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self._scaler.transform(X)
        H = self._transform(X_scaled)
        return self._output_model.predict(H)


class LSTMForecaster:
    """Windowed LSTM-style forecaster for univariate time series.

    Parameters
    ----------
    lookback:
        Number of past time steps used as input for each forecast.
    hidden_size:
        Number of units in the hidden layers of the internal model.
    random_state:
        Seed for reproducibility.
    """

    def __init__(
        self,
        lookback: int = 30,
        hidden_size: int = 64,
        random_state: int = 0,
    ) -> None:
        self.lookback = lookback
        self.hidden_size = hidden_size
        self.random_state = random_state
        self._model: Optional[_SimpleLSTMRegressor] = None
        self._train_tail: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "LSTMForecaster":
        """Train the LSTM model on *df*.

        Parameters
        ----------
        df:
            Training DataFrame (time-sorted, ascending).
        target_col:
            Name of the target column.

        Returns
        -------
        LSTMForecaster
            ``self``.
        """
        values = df[target_col].to_numpy(dtype=float)
        self._train_tail = values[-self.lookback :]   # keep for rolling forecast

        X, y = _create_sequences(values, self.lookback)
        self._model = _SimpleLSTMRegressor(
            hidden_size=self.hidden_size, random_state=self.random_state
        )
        self._model.fit(X, y)
        return self

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray:
        """Generate multi-step-ahead forecasts for each row in *df*.

        Uses a **rolling forecast** strategy: each predicted value is
        appended to the window before forecasting the next step, so the
        model can generate arbitrarily long horizons.

        Parameters
        ----------
        df:
            DataFrame whose length defines the forecast horizon.
        target_col:
            Unused — present for API compatibility.

        Returns
        -------
        np.ndarray
            Array of ``len(df)`` forecasts.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        if self._model is None or self._train_tail is None:
            raise RuntimeError("Call fit() before predict().")

        n_steps = len(df)
        window = list(self._train_tail)
        forecasts = []

        for _ in range(n_steps):
            x = np.array(window[-self.lookback :]).reshape(1, -1)
            y_hat = float(self._model.predict(x)[0])
            forecasts.append(y_hat)
            window.append(y_hat)

        return np.array(forecasts)
