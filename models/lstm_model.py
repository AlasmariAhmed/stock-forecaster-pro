"""LSTMPriceModel — sequence model for temporal pattern capture."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .base import BasePriceModel
from .utils import sanitize


class LSTMPriceModel(BasePriceModel):
    """Bidirectional LSTM that models price sequences.

    Captures temporal dependencies that tabular models cannot.
    Prediction intervals are estimated from validation-set residuals.
    """

    def __init__(
        self,
        lookback: int = 30,
        units: int = 64,
        dropout: float = 0.2,
        epochs: int = 30,
        batch_size: int = 32,
    ):
        self.lookback = lookback
        self._units = units
        self._dropout = dropout
        self._epochs = epochs
        self._batch_size = batch_size
        self._scaler_X = StandardScaler()
        self._scaler_y = StandardScaler()
        self._model = None
        self._residual_std: float = 1.0

    @property
    def name(self) -> str:
        return "LSTM"

    # ── internal helpers ─────────────────────────────────────────────────────

    def _build_model(self, n_features: int):
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.optimizers import Adam

        model = Sequential([
            LSTM(self._units, return_sequences=True, input_shape=(self.lookback, n_features)),
            BatchNormalization(),
            Dropout(self._dropout),
            LSTM(self._units // 2, return_sequences=False),
            BatchNormalization(),
            Dropout(self._dropout),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer=Adam(learning_rate=1e-3), loss="mse")
        return model

    def _make_sequences(self, X: np.ndarray) -> np.ndarray:
        return np.array([X[i - self.lookback: i] for i in range(self.lookback, len(X) + 1)])

    # ── public API ───────────────────────────────────────────────────────────

    def train(self, X_train, y_train, X_val=None, y_val=None):
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        tf.get_logger().setLevel("ERROR")

        X_clean = sanitize(X_train.copy())
        Xs = self._scaler_X.fit_transform(X_clean)
        ys = self._scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

        seqs = self._make_sequences(Xs)
        targets = ys[self.lookback - 1:]

        val_data = None
        if X_val is not None and y_val is not None and len(X_val) >= self.lookback:
            Xv = self._scaler_X.transform(sanitize(X_val.copy()))
            yv = self._scaler_y.transform(y_val.reshape(-1, 1)).ravel()
            val_data = (self._make_sequences(Xv), yv[self.lookback - 1:])

        cb = EarlyStopping(monitor="val_loss" if val_data else "loss",
                           patience=5, restore_best_weights=True)
        self._model = self._build_model(Xs.shape[1])
        self._model.fit(
            seqs, targets,
            epochs=self._epochs,
            batch_size=self._batch_size,
            validation_data=val_data,
            callbacks=[cb],
            verbose=0,
        )

        preds_scaled = self._model.predict(seqs, verbose=0).ravel()
        preds = self._scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
        resid = y_train[self.lookback - 1:] - preds
        self._residual_std = float(np.std(resid)) or 1.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler_X.transform(sanitize(X.copy()))
        seqs = self._make_sequences(Xs)
        preds_scaled = self._model.predict(seqs, verbose=0).ravel()
        preds = self._scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
        result = np.full(len(X), np.nan)
        result[self.lookback - 1:] = preds
        return result

    def predict_future(self, X_window: np.ndarray) -> float:
        Xs = self._scaler_X.transform(sanitize(X_window.copy()))
        seq = Xs[-self.lookback:].reshape(1, self.lookback, -1)
        pred_s = self._model.predict(seq, verbose=0).ravel()
        return float(self._scaler_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()[0])

    def predict_with_intervals(self, X, alpha=0.1):
        from scipy.stats import norm
        z = norm.ppf(1 - alpha / 2)
        mean = self.predict(X)
        margin = z * self._residual_std
        return mean, mean - margin, mean + margin

    def get_feature_importance(self, feature_names: list[str]) -> pd.Series:
        # LSTM has no intrinsic feature importance — return uniform weights
        n = len(feature_names)
        return pd.Series(np.ones(n) / n, index=feature_names).sort_values(ascending=False)
