"""EnsemblePriceModel — weight-optimised meta-model."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .base import BasePriceModel
from .utils import sanitize, compute_metrics


class EnsemblePriceModel(BasePriceModel):
    """Optimally-weighted ensemble of constituent price models.

    After each constituent model is individually trained, this meta-model
    finds the combination weights that minimise RMSE on the **validation set**
    (out-of-sample data the constituent models have never seen during
    their own training).

    Weight optimisation:
      • Weights are constrained to [0, 1] and must sum to 1.
      • Solved with SciPy SLSQP.
      • Falls back to equal weights if optimisation fails or only 1 model.
    """

    def __init__(self):
        self._constituent_models: dict = {}
        self._weights: np.ndarray = np.array([])
        self._model_names: list[str] = []
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "Ensemble"

    # ── training ─────────────────────────────────────────────────────────────

    def train(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        trained_models: dict,
        X_val_clean: np.ndarray | None = None,
    ) -> None:
        """Optimise ensemble weights on the validation set.

        Parameters
        ----------
        X_val, y_val     : held-out validation data
        trained_models   : dict {name: fitted BasePriceModel}
        """
        self._constituent_models = trained_models
        self._model_names = list(trained_models.keys())

        # Collect validation predictions from each constituent model
        val_preds = []
        valid_names = []
        for name in self._model_names:
            p = trained_models[name].predict(X_val)
            mask = ~np.isnan(p)
            if mask.sum() < 2:
                continue
            # Align to common non-NaN rows
            val_preds.append(p)
            valid_names.append(name)

        self._model_names = valid_names

        if len(val_preds) == 0:
            self._weights = np.array([])
            return

        if len(val_preds) == 1:
            self._weights = np.array([1.0])
            # Store residual std
            resid = y_val - val_preds[0]
            self._residual_std = float(np.std(resid[~np.isnan(resid)])) or 1.0
            return

        # Build matrix: rows = samples, cols = models
        P = np.column_stack(val_preds)          # (n_samples, n_models)
        # Use only rows where all models gave non-NaN predictions
        good = ~np.isnan(P).any(axis=1)
        P_valid = P[good]
        y_valid = y_val[good]

        n_models = P_valid.shape[1]

        def rmse_loss(weights: np.ndarray) -> float:
            w = np.abs(weights)
            w /= w.sum() + 1e-12
            ens = P_valid @ w
            return float(np.sqrt(np.mean((y_valid - ens) ** 2)))

        x0 = np.ones(n_models) / n_models
        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        result = minimize(rmse_loss, x0, method="SLSQP",
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 500, "ftol": 1e-9})

        if result.success:
            raw = np.abs(result.x)
            self._weights = raw / raw.sum()
        else:
            self._weights = x0  # fall back to equal weights

        # Residual std on validation set
        ens_preds = P_valid @ self._weights
        resid = y_valid - ens_preds
        self._residual_std = float(np.std(resid)) or 1.0

    # ── inference ────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._model_names:
            return np.full(len(X), np.nan)

        preds = [self._constituent_models[n].predict(X) for n in self._model_names]
        P = np.column_stack(preds)
        return P @ self._weights

    def predict_with_intervals(self, X, alpha=0.1):
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
        mean = self.predict(X)

        # Use spread across constituent models as extra uncertainty signal
        if len(self._model_names) > 1:
            preds = np.column_stack(
                [self._constituent_models[n].predict(X) for n in self._model_names]
            )
            model_spread = np.nanstd(preds, axis=1)
            margin = z * (self._residual_std + model_spread)
        else:
            margin = z * self._residual_std

        return mean, mean - margin, mean + margin

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        """Weighted average of constituent importances (where available)."""
        importances = []
        weights_used = []
        for i, name in enumerate(self._model_names):
            m = self._constituent_models[name]
            try:
                fi = m.get_feature_importance(feature_names)
                importances.append(fi.reindex(feature_names).fillna(0).values)
                weights_used.append(self._weights[i])
            except Exception:
                pass

        if not importances:
            n = len(feature_names)
            return pd.Series(np.ones(n) / n, index=feature_names)

        weights_used = np.array(weights_used)
        weights_used /= weights_used.sum()
        combined = np.average(np.array(importances), axis=0, weights=weights_used)
        return pd.Series(combined, index=feature_names).sort_values(ascending=False)

    @property
    def optimised_weights(self) -> dict:
        """Return {model_name: weight} for display in the UI."""
        return dict(zip(self._model_names, self._weights.tolist()))
