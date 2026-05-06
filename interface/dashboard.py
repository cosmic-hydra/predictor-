import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Catalyst Engine Dashboard", layout="wide")

st.title("🚀 Catalyst: Algorithmic Alpha & Risk Orchestration Engine")

# Sidebar for controls
st.sidebar.header("Controls")
symbol = st.sidebar.selectbox("Select Symbol", ["BTC-USDT", "ETH-USDT", "SOL-USDT"])
horizon = st.sidebar.slider("Forecast Horizon", 1, 30, 7)

# Mock Data Generation
def get_mock_data():
    dates = pd.date_range(start="2023-01-01", periods=100)
    data = pd.DataFrame({
        'date': dates,
        'price': 100 + np.cumsum(np.random.randn(100)),
        'obi': np.random.uniform(-1, 1, 100),
        'regime': np.random.randint(0, 3, 100)
    })
    return data

df = get_mock_data()

# Layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Price & Microstructure")
    fig, ax = plt.subplots()
    ax.plot(df['date'], df['price'], label="Price")
    ax2 = ax.twinx()
    ax2.bar(df['date'], df['obi'], alpha=0.3, color='orange', label="OBI")
    st.pyplot(fig)

with col2:
    st.subheader("Market Regimes (HMM)")
    fig, ax = plt.subplots()
    sns.heatmap(pd.crosstab(df['regime'], df['regime'].shift(1)), annot=True, ax=ax)
    st.pyplot(fig)

st.subheader("Risk Metrics (CVaR & Vol Target)")
col3, col4 = st.columns(2)

with col3:
    st.metric(label="Expected Shortfall (CVaR 95%)", value="-2.45%", delta="-0.12%")

with col4:
    st.metric(label="Current Vol Target Weight", value="0.85", delta="+0.05")

st.write("### Alpha Signals (RL Agent)")
st.dataframe(df.tail(10))
