"""Shared utilities: data sanitisation, metrics, walk-forward validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


# ─────────────────────────────────────────────────────────────────────────────
# Data cleaning
# ─────────────────────────────────────────────────────────────────────────────

def sanitize(X: np.ndarray) -> np.ndarray:
    """Replace inf/NaN with column means and clip to ±1e6 (float32-safe)."""
    X = X.copy().astype(np.float64)
    X = np.where(np.isinf(X), np.nan, X)
    col_means = np.nanmean(X, axis=0)
    # Replace NaN with column mean; guard against all-NaN columns
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    idx = np.where(np.isnan(X))
    X[idx] = np.take(col_means, idx[1])
    return np.clip(X, -1e6, 1e6)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return float(np.mean(true_dir == pred_dir) * 100)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-9))) * 100)
    dir_acc = directional_accuracy(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape, "Dir_Acc": dir_acc}


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward validation
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_validation(
    model_cls, X: np.ndarray, y: np.ndarray, n_splits: int = 5, **kwargs
) -> tuple[np.ndarray, np.ndarray]:
    """Time-series cross-validation using the new train() API.

    Uses the last 15 % of each training fold as an internal validation set
    for models that support early stopping.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_preds, all_true = [], []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Internal validation split for early stopping
        val_cut = int(len(X_tr) * 0.85)
        X_tr_inner, X_val = X_tr[:val_cut], X_tr[val_cut:]
        y_tr_inner, y_val = y_tr[:val_cut], y_tr[val_cut:]

        m = model_cls(**kwargs)
        m.train(X_tr_inner, y_tr_inner, X_val=X_val, y_val=y_val)
        preds = m.predict(X_te)
        mask = ~np.isnan(preds)
        all_preds.extend(preds[mask])
        all_true.extend(y_te[mask])

    return np.array(all_true), np.array(all_preds)
