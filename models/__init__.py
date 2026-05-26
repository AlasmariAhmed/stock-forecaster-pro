"""models — modular price-forecasting model suite.

Public exports
--------------
Model classes
    LinearPriceModel      Ridge regression baseline
    RandomForestPriceModel  Non-linear ensemble of decision trees
    XGBoostPriceModel     Gradient boosting with early stopping
    LightGBMPriceModel    Fast gradient boosting with early stopping
    LSTMPriceModel        Sequence neural network
    EnsemblePriceModel    Weight-optimised meta-model

Utilities
    compute_metrics       Dict of RMSE, MAE, R2, MAPE, Dir_Acc
    walk_forward_validation  Time-series cross-validation
"""

from .linear import LinearPriceModel
from .random_forest import RandomForestPriceModel
from .xgboost_model import XGBoostPriceModel
from .lgbm_model import LightGBMPriceModel
from .lstm_model import LSTMPriceModel
from .ensemble import EnsemblePriceModel
from .utils import compute_metrics, walk_forward_validation

__all__ = [
    "LinearPriceModel",
    "RandomForestPriceModel",
    "XGBoostPriceModel",
    "LightGBMPriceModel",
    "LSTMPriceModel",
    "EnsemblePriceModel",
    "compute_metrics",
    "walk_forward_validation",
]
