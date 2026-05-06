"""
models/predictor_engine.py
--------------------------
Main Predictive Analytics & Forecasting Engine.

The ``PredictorEngine`` is the top-level orchestrator that:

  1. Accepts a pandas DataFrame containing historical time-series data.
  2. Builds features (lags, rolling statistics) via the preprocessing
     pipeline.
  3. Fits up to **four** forecasting models in sequence:

       * ``NaiveForecaster``        — random-walk baseline
       * ``LinearRegressionForecaster`` — OLS regression baseline
       * ``ARIMAForecaster``        — classical statistical model
       * ``LSTMForecaster``         — deep-learning pattern recogniser
       * ``BayesianForecaster``     — probabilistic predictor

  4. Generates forecasts from all fitted models and evaluates them via
     standard regression metrics (MAE, RMSE, MAPE).
  5. Exposes the **ensemble forecast** — a weighted average of all model
     predictions where weights are proportional to inverse RMSE on the
     held-out test set.

Usage
~~~~~
    >>> from data.generate_synthetic import load_dataset
    >>> from models.predictor_engine import PredictorEngine

    >>> df = load_dataset("financial")
    >>> engine = PredictorEngine(domain="financial")
    >>> engine.fit(df)
    >>> report = engine.evaluate()
    >>> print(report)

    >>> future = engine.forecast(horizon=30)
    >>> print(future)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data.preprocess import build_features, train_test_split_temporal, scale
from models.baseline import NaiveForecaster, LinearRegressionForecaster, evaluate
from models.lstm_model import LSTMForecaster
from models.bayesian_predictor import BayesianForecaster

try:
    from models.arima_model import ARIMAForecaster
    _ARIMA_AVAILABLE = True
except ImportError:
    _ARIMA_AVAILABLE = False


# Default per-domain ARIMA orders (avoids slow grid search in demos)
_DEFAULT_ARIMA_ORDERS = {
    "financial": (2, 1, 2),
    "weather": (3, 1, 1),
    "satellite": (2, 1, 0),
}


class PredictorEngine:
    """Orchestrates the full predictive-analytics pipeline.

    Parameters
    ----------
    domain:
        One of ``"financial"``, ``"weather"``, ``"satellite"``, or any
        custom string.  Used to choose sensible ARIMA defaults.
    target_col:
        Name of the target column in the input DataFrame.
    test_ratio:
        Fraction of data held out for evaluation (temporal split).
    use_arima:
        Whether to include the ARIMA model.  Disable if statsmodels is
        not installed or when speed is a priority.
    arima_order:
        Explicit ``(p, d, q)`` for ARIMA.  If ``None``, a domain default
        or automatic selection is used.
    lstm_lookback:
        Lookback window (in periods) for the LSTM model.
    """

    def __init__(
        self,
        domain: str = "financial",
        target_col: str = "target",
        test_ratio: float = 0.2,
        use_arima: bool = True,
        arima_order: Optional[tuple] = None,
        lstm_lookback: int = 30,
    ) -> None:
        self.domain = domain
        self.target_col = target_col
        self.test_ratio = test_ratio
        self.use_arima = use_arima and _ARIMA_AVAILABLE
        self.arima_order = arima_order or _DEFAULT_ARIMA_ORDERS.get(domain)
        self.lstm_lookback = lstm_lookback

        # Will be populated by fit()
        self._train: Optional[pd.DataFrame] = None
        self._test: Optional[pd.DataFrame] = None
        self._train_raw: Optional[pd.DataFrame] = None
        self._test_raw: Optional[pd.DataFrame] = None
        self._models: Dict[str, object] = {}
        self._predictions: Dict[str, np.ndarray] = {}
        self._metrics: Dict[str, dict] = {}
        self._ensemble_weights: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "PredictorEngine":
        """Run the full training pipeline on *df*.

        Steps performed:

          1. Build lag + rolling features.
          2. Temporal train/test split.
          3. Scale features (train stats only).
          4. Fit all enabled models.

        Parameters
        ----------
        df:
            Raw input DataFrame with a ``target`` column (or the column
            named by ``self.target_col``).

        Returns
        -------
        PredictorEngine
            ``self``.
        """
        # ---- Feature engineering ----
        featured = build_features(df, target_col=self.target_col)

        # ---- Temporal split on featured data ----
        train_feat, test_feat = train_test_split_temporal(featured, self.test_ratio)

        # ---- Align raw data to the same date range as the featured test set ----
        # Feature engineering drops leading rows (lag/rolling NaNs), so the
        # featured DataFrame starts later than the raw DataFrame.  We slice the
        # raw data so that the raw test set covers the exact same time range as
        # the featured test set, ensuring y_true alignment during evaluation.
        test_raw = df.loc[test_feat.index]
        train_raw = df.loc[:test_feat.index[0]].iloc[:-1]  # all raw rows before test

        # ---- Scaling (feature columns only, not target) ----
        train_scaled, test_scaled, _ = scale(
            train_feat, test_feat, exclude_cols=[self.target_col]
        )

        self._train = train_scaled
        self._test = test_scaled
        self._train_raw = train_raw
        self._test_raw = test_raw

        # ---- Fit models ----
        self._fit_naive()
        self._fit_linear()
        self._fit_lstm()
        self._fit_bayesian()
        if self.use_arima:
            self._fit_arima()

        return self

    def _fit_naive(self) -> None:
        model = NaiveForecaster()
        model.fit(self._train_raw, target_col=self.target_col)
        self._models["naive"] = model

    def _fit_linear(self) -> None:
        model = LinearRegressionForecaster()
        model.fit(self._train, target_col=self.target_col)
        self._models["linear"] = model

    def _fit_lstm(self) -> None:
        model = LSTMForecaster(lookback=self.lstm_lookback)
        model.fit(self._train_raw, target_col=self.target_col)
        self._models["lstm"] = model

    def _fit_bayesian(self) -> None:
        model = BayesianForecaster()
        model.fit(self._train, target_col=self.target_col)
        self._models["bayesian"] = model

    def _fit_arima(self) -> None:
        model = ARIMAForecaster(order=self.arima_order)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(self._train_raw, target_col=self.target_col)
        self._models["arima"] = model

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    def evaluate(self) -> pd.DataFrame:
        """Evaluate all fitted models on the held-out test set.

        Returns
        -------
        pd.DataFrame
            Rows = models, columns = ``mae``, ``rmse``, ``mape``.
            Also computes and stores ensemble weights.
        """
        y_true = self._test_raw[self.target_col].to_numpy()

        for name, model in self._models.items():
            if name in ("naive",):
                preds = model.predict(self._test_raw, target_col=self.target_col)
            elif name == "arima":
                preds = model.predict(self._test_raw, target_col=self.target_col)
            elif name == "lstm":
                preds = model.predict(self._test_raw, target_col=self.target_col)
            else:
                preds = model.predict(self._test, target_col=self.target_col)

            self._predictions[name] = preds
            self._metrics[name] = evaluate(y_true, preds)

        # Ensemble weights = inverse RMSE (normalised)
        rmse_vals = {n: m["rmse"] for n, m in self._metrics.items()}
        inv_rmse = {n: 1.0 / max(v, 1e-9) for n, v in rmse_vals.items()}
        total = sum(inv_rmse.values())
        self._ensemble_weights = {n: v / total for n, v in inv_rmse.items()}

        # Ensemble prediction
        ensemble_pred = np.zeros(len(y_true))
        for name, weight in self._ensemble_weights.items():
            ensemble_pred += weight * self._predictions[name]
        self._predictions["ensemble"] = ensemble_pred
        self._metrics["ensemble"] = evaluate(y_true, ensemble_pred)

        rows = []
        for name, m in self._metrics.items():
            rows.append({"model": name, **m})
        report = pd.DataFrame(rows).set_index("model").sort_values("rmse")
        return report

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------

    def forecast(self, horizon: int = 30) -> pd.DataFrame:
        """Generate a multi-step forecast beyond the observed data.

        Uses the LSTM model as primary forecaster (best at multi-step
        extrapolation) with the Naive model as a fallback.

        Parameters
        ----------
        horizon:
            Number of future periods to forecast.

        Returns
        -------
        pd.DataFrame
            Columns: ``lstm_forecast``, ``naive_forecast``, and (if
            ARIMA is enabled) ``arima_forecast``.  Index is a
            DatetimeIndex starting the day after the last observation.
        """
        if not self._models:
            raise RuntimeError("Call fit() before forecast().")

        last_date = self._test_raw.index[-1]
        freq = pd.infer_freq(self._test_raw.index) or "D"
        future_index = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
        future_dummy = pd.DataFrame({self.target_col: np.nan}, index=future_index)

        result = pd.DataFrame(index=future_index)

        if "lstm" in self._models:
            result["lstm_forecast"] = self._models["lstm"].predict(
                future_dummy, target_col=self.target_col
            )

        if "naive" in self._models:
            last_val = float(self._test_raw[self.target_col].iloc[-1])
            result["naive_forecast"] = last_val

        if "arima" in self._models:
            try:
                result["arima_forecast"] = self._models["arima"].predict(
                    future_dummy, target_col=self.target_col
                )
            except Exception:
                pass

        return result

    # ------------------------------------------------------------------
    # Probabilistic forecast
    # ------------------------------------------------------------------

    def predict_with_uncertainty(
        self, df: pd.DataFrame, credibility: float = 0.95
    ) -> pd.DataFrame:
        """Return Bayesian probabilistic forecasts with credible intervals.

        Parameters
        ----------
        df:
            Feature-engineered DataFrame (same format as used in ``fit``).
        credibility:
            Width of the credible interval (e.g. 0.95 = 95 %).

        Returns
        -------
        pd.DataFrame
            Columns: ``forecast``, ``lower_ci``, ``upper_ci``,
            ``uncertainty``.
        """
        if "bayesian" not in self._models:
            raise RuntimeError("Bayesian model not fitted.  Call fit() first.")
        return self._models["bayesian"].predict_with_uncertainty(
            df, target_col=self.target_col, credibility=credibility
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def models(self) -> Dict[str, object]:
        """Return the dictionary of fitted model instances."""
        return self._models

    @property
    def metrics(self) -> Dict[str, dict]:
        """Return the dictionary of evaluation metrics per model."""
        return self._metrics

    @property
    def ensemble_weights(self) -> Dict[str, float]:
        """Return ensemble weights (inverse-RMSE normalised)."""
        return self._ensemble_weights
