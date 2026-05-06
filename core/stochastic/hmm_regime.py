import numpy as np
from hmmlearn.hmm import GaussianHMM
import pandas as pd

class HMMRegimeDetector:
    def __init__(self, n_components=3):
        self.model = GaussianHMM(n_components=n_components, covariance_type="full", n_iter=1000)
        self.n_components = n_components

    def fit(self, returns):
        """Fit the HMM model on returns data."""
        returns = np.array(returns).reshape(-1, 1)
        self.model.fit(returns)

    def predict_regime(self, returns):
        """Predict the current regime."""
        returns = np.array(returns).reshape(-1, 1)
        return self.model.predict(returns)

    def get_regime_stats(self, returns):
        """Get statistics for each regime."""
        regimes = self.predict_regime(returns)
        df = pd.DataFrame({'returns': returns.flatten(), 'regime': regimes})
        return df.groupby('regime')['returns'].agg(['mean', 'std']).reset_index()
