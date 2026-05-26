"""RandomForestPriceModel — ensemble of decision trees."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .base import BasePriceModel
from .utils import sanitize


class RandomForestPriceModel(BasePriceModel):
    """Random Forest regressor.

    Robust to outliers and captures non-linear feature interactions.
    Prediction intervals are estimated from the empirical distribution of
    individual tree predictions (percentile method).
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 10, random_state: int = 42):
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )

    @property
    def name(self) -> str:
        return "Random Forest"

    def train(self, X_train, y_train, X_val=None, y_val=None):
        # Random Forest does not benefit from an explicit validation split,
        # but we accept the signature for API consistency.
        self._model.fit(sanitize(X_train.copy()), y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(sanitize(X.copy()))

    def predict_with_intervals(self, X, alpha=0.1):
        X_clean = sanitize(X.copy())
        tree_preds = np.array([tree.predict(X_clean) for tree in self._model.estimators_])
        lower = np.percentile(tree_preds, (alpha / 2) * 100, axis=0)
        upper = np.percentile(tree_preds, (1 - alpha / 2) * 100, axis=0)
        mean = self.predict(X)
        return mean, lower, upper

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)
