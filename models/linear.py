"""LinearPriceModel — Ridge regression baseline."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .base import BasePriceModel
from .utils import sanitize


class LinearPriceModel(BasePriceModel):
    """Regularised linear (Ridge) model.

    Fast, interpretable baseline.  Feature importance is derived from the
    absolute magnitude of the fitted coefficients.
    """

    def __init__(self, alpha: float = 1.0):
        self._alpha = alpha
        self._scaler = StandardScaler()
        self._model = Ridge(alpha=alpha)
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "Linear (Ridge)"

    def train(self, X_train, y_train, X_val=None, y_val=None):
        X_clean = sanitize(X_train.copy())
        Xs = self._scaler.fit_transform(X_clean)
        self._model.fit(Xs, y_train)

        # Store residual std for interval estimation
        resid = y_train - self._model.predict(Xs)
        self._residual_std = float(np.std(resid)) or 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler.transform(sanitize(X.copy()))
        return self._model.predict(Xs)

    def predict_with_intervals(self, X, alpha=0.1):
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
        mean = self.predict(X)
        margin = z * self._residual_std
        return mean, mean - margin, mean + margin

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        coef = np.abs(self._model.coef_)
        return pd.Series(coef, index=feature_names).sort_values(ascending=False)
