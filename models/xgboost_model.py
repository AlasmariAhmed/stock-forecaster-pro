"""XGBoostPriceModel — gradient boosted trees with early stopping."""
import numpy as np
import pandas as pd

from .base import BasePriceModel
from .utils import sanitize


class XGBoostPriceModel(BasePriceModel):
    """XGBoost regressor with early stopping.

    A validation set is used to halt training when out-of-sample performance
    stops improving, preventing overfitting.
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
    ):
        self._params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )
        self._early_stopping_rounds = early_stopping_rounds
        self._model = None
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "XGBoost"

    def train(self, X_train, y_train, X_val=None, y_val=None):
        from xgboost import XGBRegressor

        X_tr = sanitize(X_train.copy())
        has_val = X_val is not None and y_val is not None and len(X_val) > 0

        constructor_params = dict(self._params)
        if has_val:
            constructor_params["early_stopping_rounds"] = self._early_stopping_rounds

        self._model = XGBRegressor(**constructor_params)

        fit_kwargs: dict = {"verbose": False}
        if has_val:
            X_v = sanitize(X_val.copy())
            fit_kwargs["eval_set"] = [(X_v, y_val)]

        self._model.fit(X_tr, y_train, **fit_kwargs)

        resid = y_train - self._model.predict(X_tr)
        self._residual_std = float(np.std(resid)) or 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(sanitize(X.copy()))

    def predict_with_intervals(self, X, alpha=0.1):
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
        mean = self.predict(X)
        margin = z * self._residual_std
        return mean, mean - margin, mean + margin

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        scores = self._model.feature_importances_
        return pd.Series(scores, index=feature_names).sort_values(ascending=False)
