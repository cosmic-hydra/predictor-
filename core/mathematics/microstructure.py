import numpy as np
from numba import njit

@njit
def calculate_microprice(bid_price, bid_size, ask_price, ask_size):
    """
    Calculate the microprice based on order book imbalance.
    P* = (P_bid * S_ask + P_ask * S_bid) / (S_bid + S_ask)
    """
    return (bid_price * ask_size + ask_price * bid_size) / (bid_size + ask_size)

@njit
def calculate_obi(bid_size, ask_size):
    """
    Calculate the Order Book Imbalance (OBI).
    OBI = (S_bid - S_ask) / (S_bid + S_ask)
    """
    return (bid_size - ask_size) / (bid_size + ask_size)

def get_microstructure_features(df):
    """
    Compute microstructure features for a given dataframe.
    Expects columns: bid_p, bid_s, ask_p, ask_s
    """
    df['microprice'] = calculate_microprice(df['bid_p'].values, df['bid_s'].values, 
                                            df['ask_p'].values, df['ask_s'].values)
    df['obi'] = calculate_obi(df['bid_s'].values, df['ask_s'].values)
    return df
