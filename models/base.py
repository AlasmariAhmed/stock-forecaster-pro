"""Abstract base class for all price model implementations."""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd


class BasePriceModel(ABC):
    """Common interface every model in the suite must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name displayed in the UI."""

    @abstractmethod
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        """Fit the model.

        Parameters
        ----------
        X_train, y_train : training data
        X_val, y_val     : optional validation set used for early stopping
                           (XGBoost, LightGBM) and ensemble weight optimisation.
        """

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return point-estimate predictions (shape: [n_samples])."""

    @abstractmethod
    def predict_with_intervals(
        self, X: np.ndarray, alpha: float = 0.1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, lower, upper) arrays at confidence level 1-alpha."""

    @abstractmethod
    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        """Return a Series mapping feature name → importance, sorted descending."""
