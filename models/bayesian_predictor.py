"""
models/bayesian_predictor.py
----------------------------
Bayesian probabilistic forecasting with online updating.

Instead of outputting a single point estimate, the Bayesian predictor
expresses every forecast as a **probability distribution**, reflecting
the model's uncertainty about the future.

Core ideas
~~~~~~~~~~
* **Prior** — initial belief about model parameters before observing data.
* **Likelihood** — how probable the observed data is under a given model.
* **Posterior** — updated belief after conditioning on observed data
  (proportional to prior × likelihood by Bayes' theorem).
* **Posterior predictive** — distribution over *future* values obtained
  by marginalising the posterior over model parameters.

This module implements **Bayesian Linear Regression** with a Normal-
Inverse-Gamma conjugate prior, which admits an analytical (closed-form)
posterior.  This gives:

  * Predictive mean       — point forecast.
  * Predictive variance   — uncertainty estimate.
  * Credible interval     — probabilistic confidence band.

The model also supports **online Bayesian updating**: call ``update()``
repeatedly as new observations arrive and the posterior is refined.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


class BayesianLinearRegressor:
    """Bayesian linear regression with Normal-Inverse-Gamma conjugate prior.

    The model assumes:

        y  =  X β + ε,   ε ~ N(0, σ²)

    with a Normal-Inverse-Gamma prior over (β, σ²):

        β | σ²  ~  N(μ₀, σ² V₀)
        σ²      ~  InvGamma(a₀, b₀)

    Parameters
    ----------
    prior_mean:
        Prior mean vector **μ₀** of shape ``(n_features,)``.  If
        ``None``, zero-initialised at fit time.
    prior_precision:
        Prior precision scalar (inverse variance scale) used to build
        ``V₀ = (1/prior_precision) * I``.  Larger values = stronger
        prior towards zero (more regularisation).
    prior_alpha:
        Shape parameter *a₀* of the Inverse-Gamma prior on σ².
    prior_beta:
        Scale parameter *b₀* of the Inverse-Gamma prior on σ².
    """

    def __init__(
        self,
        prior_precision: float = 1.0,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> None:
        self.prior_precision = prior_precision
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

        # Posterior parameters (updated during fit / online update)
        self._mu_n: Optional[np.ndarray] = None
        self._V_n: Optional[np.ndarray] = None
        self._a_n: float = prior_alpha
        self._b_n: float = prior_beta
        self._n_features: Optional[int] = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        """Prepend a bias column of ones to *X*."""
        return np.hstack([np.ones((len(X), 1)), X])

    def _init_prior(self, n_features: int) -> None:
        """Initialise prior parameters for *n_features* input features."""
        self._n_features = n_features
        d = n_features + 1   # +1 for bias
        self._mu_n = np.zeros(d)
        self._V_n = (1.0 / self.prior_precision) * np.eye(d)
        self._a_n = self.prior_alpha
        self._b_n = self.prior_beta

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianLinearRegressor":
        """Compute the analytical posterior given training data.

        Parameters
        ----------
        X:
            Feature matrix of shape ``(n_samples, n_features)``.
        y:
            Target vector of shape ``(n_samples,)``.

        Returns
        -------
        BayesianLinearRegressor
            ``self``.
        """
        self._init_prior(X.shape[1])
        Phi = self._design_matrix(X)
        self._update_posterior(Phi, y)
        return self

    def _update_posterior(self, Phi: np.ndarray, y: np.ndarray) -> None:
        """Update posterior parameters given design matrix *Phi* and *y*."""
        n = len(y)
        V0_inv = np.linalg.inv(self._V_n)
        PhiTPhi = Phi.T @ Phi
        V_n_new_inv = V0_inv + PhiTPhi
        self._V_n = np.linalg.inv(V_n_new_inv)
        self._mu_n = self._V_n @ (V0_inv @ self._mu_n + Phi.T @ y)
        self._a_n = self._a_n + n / 2.0
        residuals = y - Phi @ self._mu_n
        self._b_n = (
            self._b_n
            + 0.5 * (y @ y + self._mu_n @ V0_inv @ self._mu_n - self._mu_n @ V_n_new_inv @ self._mu_n)
        )

    def update(self, X: np.ndarray, y: np.ndarray) -> "BayesianLinearRegressor":
        """Online Bayesian update with new observations.

        The current posterior becomes the new prior and is updated with
        the batch ``(X, y)``.  This allows the model to refine its
        beliefs as fresh data arrives without full re-fitting.

        Parameters
        ----------
        X:
            New feature matrix of shape ``(n_new_samples, n_features)``.
        y:
            New target vector of shape ``(n_new_samples,)``.

        Returns
        -------
        BayesianLinearRegressor
            ``self``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        if self._mu_n is None:
            raise RuntimeError("Call fit() before update().")
        Phi = self._design_matrix(X)
        self._update_posterior(Phi, y)
        return self

    def predict(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive mean and variance.

        The posterior predictive distribution for a new input **x** is
        a Student-t distribution.  This method returns the mean and
        variance of that distribution.

        Parameters
        ----------
        X:
            Feature matrix of shape ``(n_test, n_features)``.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            ``(mean, variance)`` each of shape ``(n_test,)``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        if self._mu_n is None:
            raise RuntimeError("Call fit() before predict().")
        Phi = self._design_matrix(X)
        mean = Phi @ self._mu_n
        sigma2_hat = self._b_n / self._a_n  # posterior mean of σ²
        var = sigma2_hat * (1 + np.sum(Phi @ self._V_n * Phi, axis=1))
        return mean, var

    def predict_interval(
        self, X: np.ndarray, credibility: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return point forecasts with credible intervals.

        Parameters
        ----------
        X:
            Feature matrix of shape ``(n_test, n_features)``.
        credibility:
            Probability mass to include in the interval (e.g. 0.95).

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(mean, lower_bound, upper_bound)`` each of length
            ``n_test``.
        """
        from scipy.stats import t as t_dist

        mean, var = self.predict(X)
        std = np.sqrt(np.maximum(var, 0))
        df = 2 * self._a_n   # degrees of freedom of predictive t-dist
        alpha = 1 - credibility
        t_crit = float(t_dist.ppf(1 - alpha / 2, df=df))
        return mean, mean - t_crit * std, mean + t_crit * std


class BayesianForecaster:
    """DataFrame-level wrapper around :class:`BayesianLinearRegressor`.

    Accepts ``pd.DataFrame`` inputs like the other Predictor model
    classes and delegates to the underlying Bayesian regressor.

    Parameters
    ----------
    feature_cols:
        Column names to use as regressors.  If ``None``, all columns
        except *target_col* are used.
    prior_precision:
        Forwarded to :class:`BayesianLinearRegressor`.
    """

    def __init__(
        self,
        feature_cols: Optional[list] = None,
        prior_precision: float = 0.1,
    ) -> None:
        self.feature_cols = feature_cols
        self._regressor = BayesianLinearRegressor(prior_precision=prior_precision)
        self._fitted = False

    def _get_X(self, df: pd.DataFrame, target_col: str) -> np.ndarray:
        cols = self.feature_cols or [c for c in df.columns if c != target_col]
        return df[cols].to_numpy(dtype=float)

    def fit(self, df: pd.DataFrame, target_col: str = "target") -> "BayesianForecaster":
        """Fit the Bayesian model.

        Parameters
        ----------
        df:
            Training DataFrame.
        target_col:
            Target column name.

        Returns
        -------
        BayesianForecaster
            ``self``.
        """
        X = self._get_X(df, target_col)
        y = df[target_col].to_numpy(dtype=float)
        self._regressor.fit(X, y)
        self._fitted = True
        self._target_col = target_col
        return self

    def predict(self, df: pd.DataFrame, target_col: str = "target") -> np.ndarray:
        """Return posterior predictive mean for each row of *df*.

        Parameters
        ----------
        df:
            Test DataFrame.
        target_col:
            Used to exclude the target from features.

        Returns
        -------
        np.ndarray
            Point forecasts of length ``len(df)``.
        """
        X = self._get_X(df, target_col)
        mean, _ = self._regressor.predict(X)
        return mean

    def predict_with_uncertainty(
        self, df: pd.DataFrame, target_col: str = "target", credibility: float = 0.95
    ) -> pd.DataFrame:
        """Return probabilistic forecasts with credible intervals.

        Parameters
        ----------
        df:
            Test DataFrame.
        target_col:
            Used to exclude the target from features.
        credibility:
            Probability mass of the credible interval.

        Returns
        -------
        pd.DataFrame
            Columns: ``forecast``, ``lower_ci``, ``upper_ci``,
            ``uncertainty`` (half-width of the credible interval).
        """
        X = self._get_X(df, target_col)
        mean, lower, upper = self._regressor.predict_interval(X, credibility)
        return pd.DataFrame(
            {
                "forecast": mean,
                "lower_ci": lower,
                "upper_ci": upper,
                "uncertainty": (upper - lower) / 2,
            },
            index=df.index,
        )
