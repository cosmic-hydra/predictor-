import numpy as np

def calculate_cvar(returns, alpha=0.05):
    """
    Calculate the Conditional Value at Risk (CVaR) / Expected Shortfall.
    """
    var = np.percentile(returns, alpha * 100)
    return returns[returns <= var].mean()

def calculate_rolling_cvar(returns, window=252, alpha=0.05):
    """
    Calculate rolling CVaR.
    """
    return returns.rolling(window=window).apply(lambda x: calculate_cvar(x, alpha))
