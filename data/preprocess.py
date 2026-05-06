"""
data/preprocess.py
------------------
Data-preprocessing pipeline for the Predictor forecasting engine.

Responsibilities
~~~~~~~~~~~~~~~~
* Impute missing values using forward-fill then backward-fill (simple
  statistical imputation appropriate for time series).
* Normalise / standardise numerical columns.
* Create lagged features and rolling-window statistics that downstream
  models use as input.
* Perform a deterministic train/test split that respects temporal order
  (no data leakage).

All functions are stateless and pure — they accept a DataFrame and return
a new DataFrame, leaving the original untouched.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with forward-fill then backward-fill.

    Parameters
    ----------
    df:
        Input DataFrame (time-indexed recommended).

    Returns
    -------
    pd.DataFrame
        A copy of *df* with no NaN values.
    """
    return df.ffill().bfill()


def add_lag_features(
    df: pd.DataFrame,
    target_col: str = "target",
    lags: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Append lagged versions of *target_col* as new columns.

    Parameters
    ----------
    df:
        Input DataFrame.
    target_col:
        The column to create lags for.
    lags:
        List of integer lag periods.  Defaults to ``[1, 7, 14, 30]``.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with added ``lag_<n>`` columns, NaN rows dropped.
    """
    if lags is None:
        lags = [1, 7, 14, 30]
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)
    return out.dropna()


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str = "target",
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Append rolling-mean and rolling-std features for *target_col*.

    Parameters
    ----------
    df:
        Input DataFrame.
    target_col:
        Column to compute rolling statistics over.
    windows:
        List of window sizes in periods.  Defaults to ``[7, 30]``.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with added ``rolling_mean_<w>`` and
        ``rolling_std_<w>`` columns, NaN rows dropped.
    """
    if windows is None:
        windows = [7, 30]
    out = df.copy()
    for w in windows:
        out[f"rolling_mean_{w}"] = out[target_col].rolling(w).mean()
        out[f"rolling_std_{w}"] = out[target_col].rolling(w).std()
    return out.dropna()


def scale(
    train: pd.DataFrame,
    test: pd.DataFrame,
    exclude_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standardise features using statistics derived from *train* only.

    The same ``StandardScaler`` fitted on the training set is applied to
    the test set so that there is no leakage of future statistics.

    Parameters
    ----------
    train:
        Training DataFrame.
    test:
        Test DataFrame.
    exclude_cols:
        Columns to leave unscaled (e.g. binary flags or the target).
        Defaults to ``["target"]``.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]
        Scaled training DataFrame, scaled test DataFrame, fitted scaler.
    """
    if exclude_cols is None:
        exclude_cols = ["target"]

    feature_cols = [c for c in train.columns if c not in exclude_cols]
    scaler = StandardScaler()

    train_out = train.copy()
    test_out = test.copy()

    train_out[feature_cols] = scaler.fit_transform(train[feature_cols])
    test_out[feature_cols] = scaler.transform(test[feature_cols])

    return train_out, test_out, scaler


def train_test_split_temporal(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split *df* into training and test sets respecting temporal order.

    The last ``test_ratio`` fraction of rows become the test set.  No
    shuffling is performed so future data never leaks into training.

    Parameters
    ----------
    df:
        Input DataFrame sorted by time (ascending).
    test_ratio:
        Fraction of data to reserve for testing (0 < test_ratio < 1).

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, test_df)``
    """
    if not 0 < test_ratio < 1:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def build_features(
    df: pd.DataFrame,
    target_col: str = "target",
    lags: Optional[List[int]] = None,
    windows: Optional[List[int]] = None,
) -> pd.DataFrame:
    """Convenience wrapper: impute → add lags → add rolling features.

    Parameters
    ----------
    df:
        Raw input DataFrame.
    target_col:
        Name of the target column.
    lags:
        Lag periods forwarded to :func:`add_lag_features`.
    windows:
        Window sizes forwarded to :func:`add_rolling_features`.

    Returns
    -------
    pd.DataFrame
        Feature-rich DataFrame ready for model training.
    """
    out = impute(df)
    out = add_lag_features(out, target_col=target_col, lags=lags)
    out = add_rolling_features(out, target_col=target_col, windows=windows)
    return out
