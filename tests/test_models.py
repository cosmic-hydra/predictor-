"""
tests/test_models.py
--------------------
Unit and integration tests for the Predictor forecasting engine.

Test coverage
~~~~~~~~~~~~~
* Data generation (all three synthetic domains)
* Preprocessing pipeline (imputation, lag features, rolling features,
  scaling, temporal split)
* NaiveForecaster
* LinearRegressionForecaster
* LSTMForecaster
* BayesianForecaster / BayesianLinearRegressor
* ARIMAForecaster (skipped if statsmodels not installed)
* PredictorEngine end-to-end (fit → evaluate → forecast)
* Walk-forward backtester
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def financial_df():
    from data.generate_synthetic import load_dataset
    return load_dataset("financial", n_periods=300, seed=0)


@pytest.fixture(scope="session")
def weather_df():
    from data.generate_synthetic import load_dataset
    return load_dataset("weather", n_periods=300, seed=1)


@pytest.fixture(scope="session")
def satellite_df():
    from data.generate_synthetic import load_dataset
    return load_dataset("satellite", n_periods=300, seed=2)


@pytest.fixture(scope="session")
def featured_financial(financial_df):
    from data.preprocess import build_features
    return build_features(financial_df)


# ---------------------------------------------------------------------------
# Data generation tests
# ---------------------------------------------------------------------------


class TestDataGeneration:
    def test_financial_shape(self, financial_df):
        assert len(financial_df) == 300
        assert "target" in financial_df.columns

    def test_weather_shape(self, weather_df):
        assert len(weather_df) == 300
        assert "target" in weather_df.columns

    def test_satellite_shape(self, satellite_df):
        assert len(satellite_df) == 300
        assert "target" in satellite_df.columns

    def test_no_nan_in_generated_data(self, financial_df, weather_df, satellite_df):
        for df in (financial_df, weather_df, satellite_df):
            assert not df.isnull().any().any()

    def test_unknown_domain_raises(self):
        from data.generate_synthetic import load_dataset
        with pytest.raises(ValueError, match="Unknown domain"):
            load_dataset("nonexistent_domain")

    def test_reproducibility(self):
        from data.generate_synthetic import load_dataset
        df1 = load_dataset("financial", seed=42)
        df2 = load_dataset("financial", seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        from data.generate_synthetic import load_dataset
        df1 = load_dataset("financial", seed=1)
        df2 = load_dataset("financial", seed=2)
        assert not df1["target"].equals(df2["target"])


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------


class TestPreprocessing:
    def test_impute_fills_nans(self):
        from data.preprocess import impute
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 3.0]})
        out = impute(df)
        assert not out.isnull().any().any()

    def test_lag_features_added(self, financial_df):
        from data.preprocess import add_lag_features
        out = add_lag_features(financial_df, lags=[1, 7])
        assert "lag_1" in out.columns
        assert "lag_7" in out.columns
        assert not out.isnull().any().any()

    def test_rolling_features_added(self, financial_df):
        from data.preprocess import add_rolling_features
        out = add_rolling_features(financial_df, windows=[7])
        assert "rolling_mean_7" in out.columns
        assert "rolling_std_7" in out.columns

    def test_temporal_split_no_shuffle(self, financial_df):
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df, test_ratio=0.2)
        assert train.index[-1] < test.index[0]
        assert len(train) + len(test) == len(financial_df)

    def test_temporal_split_bad_ratio(self, financial_df):
        from data.preprocess import train_test_split_temporal
        with pytest.raises(ValueError):
            train_test_split_temporal(financial_df, test_ratio=1.5)

    def test_scale_no_leakage(self, featured_financial):
        from data.preprocess import scale, train_test_split_temporal
        train, test = train_test_split_temporal(featured_financial)
        train_s, test_s, scaler = scale(train, test)
        # Feature cols in train should be approximately zero-mean
        feature_cols = [c for c in train_s.columns if c != "target"]
        assert abs(train_s[feature_cols].mean().mean()) < 0.1

    def test_build_features_pipeline(self, financial_df):
        from data.preprocess import build_features
        out = build_features(financial_df)
        assert "lag_1" in out.columns
        assert "rolling_mean_7" in out.columns
        assert not out.isnull().any().any()


# ---------------------------------------------------------------------------
# Baseline model tests
# ---------------------------------------------------------------------------


class TestNaiveForecaster:
    def test_fit_predict_shape(self, financial_df):
        from models.baseline import NaiveForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        model = NaiveForecaster()
        model.fit(train)
        preds = model.predict(test)
        assert len(preds) == len(test)

    def test_predictions_are_finite(self, financial_df):
        from models.baseline import NaiveForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        model = NaiveForecaster()
        preds = model.fit(train).predict(test)
        assert np.all(np.isfinite(preds))


class TestLinearRegressionForecaster:
    def test_fit_predict(self, featured_financial):
        from models.baseline import LinearRegressionForecaster
        from data.preprocess import train_test_split_temporal, scale
        train, test = train_test_split_temporal(featured_financial)
        train_s, test_s, _ = scale(train, test)
        model = LinearRegressionForecaster()
        model.fit(train_s)
        preds = model.predict(test_s)
        assert len(preds) == len(test_s)
        assert np.all(np.isfinite(preds))

    def test_predict_before_fit_raises(self, featured_financial):
        from models.baseline import LinearRegressionForecaster
        from data.preprocess import train_test_split_temporal
        _, test = train_test_split_temporal(featured_financial)
        model = LinearRegressionForecaster()
        with pytest.raises(RuntimeError):
            model.predict(test)

    def test_evaluate_returns_dict(self):
        from models.baseline import evaluate
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        metrics = evaluate(y_true, y_pred)
        assert set(metrics.keys()) == {"mae", "rmse", "mape"}
        assert all(np.isfinite(v) for v in metrics.values())


# ---------------------------------------------------------------------------
# LSTM model tests
# ---------------------------------------------------------------------------


class TestLSTMForecaster:
    def test_fit_predict(self, financial_df):
        from models.lstm_model import LSTMForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        model = LSTMForecaster(lookback=10, hidden_size=16)
        model.fit(train)
        preds = model.predict(test)
        assert len(preds) == len(test)
        assert np.all(np.isfinite(preds))

    def test_predict_before_fit_raises(self, financial_df):
        from models.lstm_model import LSTMForecaster
        from data.preprocess import train_test_split_temporal
        _, test = train_test_split_temporal(financial_df)
        model = LSTMForecaster(lookback=10)
        with pytest.raises(RuntimeError):
            model.predict(test)

    def test_reproducibility(self, financial_df):
        from models.lstm_model import LSTMForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        p1 = LSTMForecaster(lookback=10, random_state=99).fit(train).predict(test)
        p2 = LSTMForecaster(lookback=10, random_state=99).fit(train).predict(test)
        np.testing.assert_array_equal(p1, p2)


# ---------------------------------------------------------------------------
# Bayesian model tests
# ---------------------------------------------------------------------------


class TestBayesianForecaster:
    def test_fit_predict(self, featured_financial):
        from models.bayesian_predictor import BayesianForecaster
        from data.preprocess import train_test_split_temporal, scale
        train, test = train_test_split_temporal(featured_financial)
        train_s, test_s, _ = scale(train, test)
        model = BayesianForecaster()
        model.fit(train_s)
        preds = model.predict(test_s)
        assert len(preds) == len(test_s)
        assert np.all(np.isfinite(preds))

    def test_predict_with_uncertainty(self, featured_financial):
        from models.bayesian_predictor import BayesianForecaster
        from data.preprocess import train_test_split_temporal, scale
        train, test = train_test_split_temporal(featured_financial)
        train_s, test_s, _ = scale(train, test)
        model = BayesianForecaster()
        model.fit(train_s)
        result = model.predict_with_uncertainty(test_s)
        assert set(result.columns) == {"forecast", "lower_ci", "upper_ci", "uncertainty"}
        # All uncertainties should be non-negative
        assert (result["uncertainty"] >= 0).all()
        # Lower bound should always be <= upper bound
        assert (result["lower_ci"] <= result["upper_ci"]).all()

    def test_online_update(self):
        from models.bayesian_predictor import BayesianLinearRegressor
        rng = np.random.default_rng(0)
        X_train = rng.standard_normal((50, 3))
        y_train = X_train @ np.array([1.0, -0.5, 2.0]) + rng.standard_normal(50)
        X_new = rng.standard_normal((10, 3))
        y_new = X_new @ np.array([1.0, -0.5, 2.0]) + rng.standard_normal(10)

        model = BayesianLinearRegressor()
        model.fit(X_train, y_train)
        mean_before, _ = model.predict(X_new)
        model.update(X_new, y_new)
        mean_after, _ = model.predict(X_new)
        # After online update the model should change
        assert not np.allclose(mean_before, mean_after)

    def test_update_before_fit_raises(self):
        from models.bayesian_predictor import BayesianLinearRegressor
        model = BayesianLinearRegressor()
        with pytest.raises(RuntimeError):
            model.update(np.ones((5, 2)), np.ones(5))


# ---------------------------------------------------------------------------
# ARIMA model tests (conditional on statsmodels)
# ---------------------------------------------------------------------------


statsmodels_available = importlib.util.find_spec("statsmodels") is not None


@pytest.mark.skipif(not statsmodels_available, reason="statsmodels not installed")
class TestARIMAForecaster:
    def test_fit_predict(self, financial_df):
        from models.arima_model import ARIMAForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        model = ARIMAForecaster(order=(1, 1, 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train)
        preds = model.predict(test)
        assert len(preds) == len(test)
        assert np.all(np.isfinite(preds))

    def test_fitted_order_stored(self, financial_df):
        from models.arima_model import ARIMAForecaster
        from data.preprocess import train_test_split_temporal
        train, _ = train_test_split_temporal(financial_df)
        model = ARIMAForecaster(order=(2, 1, 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train)
        assert model.fitted_order == (2, 1, 1)

    def test_predict_with_confidence(self, financial_df):
        from models.arima_model import ARIMAForecaster
        from data.preprocess import train_test_split_temporal
        train, test = train_test_split_temporal(financial_df)
        model = ARIMAForecaster(order=(1, 1, 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train)
        ci = model.predict_with_confidence(test)
        assert set(ci.columns) == {"forecast", "lower_ci", "upper_ci"}
        assert (ci["lower_ci"] <= ci["upper_ci"]).all()


# ---------------------------------------------------------------------------
# PredictorEngine end-to-end tests
# ---------------------------------------------------------------------------


class TestPredictorEngine:
    def test_fit_evaluate(self, financial_df):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine(domain="financial", use_arima=False, lstm_lookback=10)
        engine.fit(financial_df)
        report = engine.evaluate()
        assert "naive" in report.index
        assert "linear" in report.index
        assert "lstm" in report.index
        assert "bayesian" in report.index
        assert "ensemble" in report.index
        assert (report["rmse"] >= 0).all()

    def test_forecast_returns_future_dates(self, financial_df):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine(domain="financial", use_arima=False, lstm_lookback=10)
        engine.fit(financial_df)
        future = engine.forecast(horizon=10)
        assert len(future) == 10
        assert (future.index > financial_df.index[-1]).all()

    def test_forecast_before_fit_raises(self):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine()
        with pytest.raises(RuntimeError):
            engine.forecast()

    def test_weather_domain(self, weather_df):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine(domain="weather", use_arima=False, lstm_lookback=10)
        engine.fit(weather_df)
        report = engine.evaluate()
        assert len(report) >= 4

    def test_satellite_domain(self, satellite_df):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine(domain="satellite", use_arima=False, lstm_lookback=10)
        engine.fit(satellite_df)
        report = engine.evaluate()
        assert len(report) >= 4

    def test_ensemble_weights_sum_to_one(self, financial_df):
        from models.predictor_engine import PredictorEngine
        engine = PredictorEngine(domain="financial", use_arima=False, lstm_lookback=10)
        engine.fit(financial_df)
        engine.evaluate()
        total = sum(engine.ensemble_weights.values())
        assert abs(total - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Backtest tests
# ---------------------------------------------------------------------------


class TestWalkForwardBacktester:
    def test_basic_run(self, financial_df):
        from tests.backtest import WalkForwardBacktester
        from models.baseline import NaiveForecaster
        model = NaiveForecaster()
        bt = WalkForwardBacktester(model, initial_train_ratio=0.7, step_size=10)
        report = bt.run(financial_df)
        summary = report.summary()
        assert summary["n_predictions"] > 0
        assert np.isfinite(summary["mae"])
        assert np.isfinite(summary["rmse"])

    def test_compare_models(self, financial_df):
        from tests.backtest import compare_models
        from models.baseline import NaiveForecaster, LinearRegressionForecaster
        from data.preprocess import build_features

        featured = build_features(financial_df)
        models = {
            "naive": NaiveForecaster(),
            "linear": LinearRegressionForecaster(),
        }
        result = compare_models(models, featured, step_size=10)
        assert "naive" in result.index
        assert "linear" in result.index

    def test_report_summary_fields(self, financial_df):
        from tests.backtest import WalkForwardBacktester
        from models.baseline import NaiveForecaster
        model = NaiveForecaster()
        bt = WalkForwardBacktester(model, initial_train_ratio=0.7, step_size=20)
        summary = bt.run(financial_df).summary()
        for key in ("mae", "rmse", "mape_pct", "r2", "bias"):
            assert key in summary.index
