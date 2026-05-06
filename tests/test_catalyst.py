import pytest
import numpy as np
import pandas as pd
from core.mathematics.microstructure import calculate_microprice, calculate_obi
from core.mathematics.fractal import calculate_hurst_exponent
from risk.cvar import calculate_cvar

def test_microprice():
    bid_p, bid_s = 100.0, 10.0
    ask_p, ask_s = 101.0, 20.0
    # P* = (100*20 + 101*10) / 30 = (2000 + 1010) / 30 = 3010 / 30 = 100.333...
    mp = calculate_microprice(bid_p, bid_s, ask_p, ask_s)
    assert np.isclose(mp, 100.33333333)

def test_obi():
    bid_s, ask_s = 10.0, 20.0
    # OBI = (10 - 20) / (10 + 20) = -10 / 30 = -0.333...
    obi = calculate_obi(bid_s, ask_s)
    assert np.isclose(obi, -0.33333333)

def test_hurst():
    # Random walk should have Hurst around 0.5
    np.random.seed(42)
    ts = np.cumsum(np.random.randn(1000))
    h = calculate_hurst_exponent(ts)
    assert 0.4 < h < 0.6

def test_cvar():
    returns = np.array([-0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05])
    # 5% alpha on 7 elements is roughly the first element
    cvar = calculate_cvar(returns, alpha=0.15)
    assert cvar < 0
