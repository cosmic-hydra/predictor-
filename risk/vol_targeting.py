import numpy as np
import pandas as pd

def calculate_volatility_target_weight(realized_vol, target_vol=0.15):
    """
    Calculate the weight for a portfolio to achieve a target volatility.
    Weight = Target Volatility / Realized Volatility
    """
    if realized_vol == 0:
        return 1.0
    return target_vol / realized_vol

def apply_vol_targeting(returns, target_vol=0.15, window=22):
    """
    Apply dynamic volatility targeting to a return series.
    """
    realized_vol = returns.rolling(window=window).std() * np.sqrt(252)
    weights = realized_vol.apply(lambda x: calculate_volatility_target_weight(x, target_vol))
    # Lag weights by 1 day to avoid look-ahead bias
    weights = weights.shift(1)
    return returns * weights
