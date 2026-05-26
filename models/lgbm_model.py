"""LightGBMPriceModel — fast gradient boosting with early stopping."""
import numpy as np
import pandas as pd

from .base import BasePriceModel
from .utils import sanitize


class LightGBMPriceModel(BasePriceModel):
    """LightGBM regressor with early stopping.

    Leaf-wise tree growth makes it faster and more memory-efficient than
    XGBoost on large feature sets.  Early stopping on a validation set
    prevents overfitting.
    """

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        num_leaves: int = 63,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
    ):
        self._params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
        self._early_stopping_rounds = early_stopping_rounds
        self._model = None
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "LightGBM"

    def train(self, X_train, y_train, X_val=None, y_val=None):
        import lightgbm as lgb

        X_tr = sanitize(X_train.copy())
        callbacks = [lgb.log_evaluation(period=-1)]

        fit_kwargs: dict = {}
        if X_val is not None and y_val is not None and len(X_val) > 0:
            X_v = sanitize(X_val.copy())
            fit_kwargs["eval_set"] = [(X_v, y_val)]
            callbacks.append(lgb.early_stopping(self._early_stopping_rounds, verbose=False))

        self._model = lgb.LGBMRegressor(**self._params)
        self._model.fit(X_tr, y_train, callbacks=callbacks, **fit_kwargs)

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
