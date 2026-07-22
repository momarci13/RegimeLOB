from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class CausalRegimeModel:
    """Train-only regime clustering over lagged rolling liquidity/volatility statistics."""

    def __init__(self, n_regimes: int = 3, random_state: int = 42):
        self.n_regimes = n_regimes
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=n_regimes, n_init=20, random_state=random_state)

    @staticmethod
    def _inputs(features: pd.DataFrame) -> pd.DataFrame:
        # Shift one event so regime assignment never consumes the current prediction target.
        values = features[["realized_vol_20", "spread_bps", "weighted_imbalance"]].shift(1)
        return values.ffill().fillna(0.0)

    def fit(self, train_features: pd.DataFrame) -> "CausalRegimeModel":
        values = self._inputs(train_features)
        self.model.fit(self.scaler.fit_transform(values))
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        values = self._inputs(features)
        return self.model.predict(self.scaler.transform(values))

