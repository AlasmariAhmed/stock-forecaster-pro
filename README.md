# Stock Forecaster Pro

A machine-learning dashboard for short-horizon stock price forecasting. Combines six different models, ~60 engineered technical features, and news-sentiment scoring into an interactive Streamlit interface (branded in-app as *Aman Smart Investing*). Supports US equities and international tickers, including Saudi Exchange `.SR` symbols.

> Educational project. Forecasts carry significant uncertainty. Not financial advice.

![Stock Forecaster Pro dashboard](docs/dashboard.png)
![Stock Forecaster Pro dashboard](docs/aman.png)
![Stock Forecaster Pro dashboard](docs/aman2.png)


## What it does

Pick a ticker, configure the run from the sidebar, and click **Train Models & Forecast**. The dashboard is organised into six tabs:

1. **Price & Indicators** — candlestick price history with optional overlays (moving averages, Bollinger bands, RSI, MACD, volume) and a returns distribution.
2. **Model Training** — trains your selected models on the chosen stock, reports test-set metrics (RMSE, MAE, R², MAPE, Directional Accuracy), shows the optimised ensemble weights, and ranks feature importance.
3. **Forecast** — 7 / 14 / 30-day forward price forecast using the top-3 models by directional accuracy (averaged equally), with confidence bands derived from realised volatility. Individual-model forecasts are also available for side-by-side comparison.
4. **Backtesting** — walk-forward `TimeSeriesSplit` cross-validation, residual plot, and an actual-vs-predicted overlay on the hold-out test set.
5. **Market Sentiment** — VADER sentiment scoring on company news (Finnhub API with Google News RSS fallback), aggregated to daily features that the models consume. Includes a gauge for the latest trading day, a 60-day sentiment history, and the five most recent scored headlines.
6. **Insights** — rule-based technical signals (RSI overbought/oversold, MACD cross, moving-average stacking, Bollinger position, volume spikes), latest news sentiment, and a summary of trained-model accuracy.

## Model suite

All models implement a single interface (`train`, `predict`, `predict_with_intervals`, `get_feature_importance`), so the dashboard treats them interchangeably.

| Model              | Library              | Notes                                                                    |
| ------------------ | -------------------- | ------------------------------------------------------------------------ |
| Linear (Ridge)     | scikit-learn         | Regularised linear baseline; importance via `abs(coef)`                  |
| Random Forest      | scikit-learn         | Non-linear ensemble; intervals from per-tree prediction percentiles      |
| XGBoost            | xgboost ≥ 3          | Gradient boosting with early stopping on the validation set              |
| LightGBM           | lightgbm             | Fast leaf-wise boosting with early stopping                              |
| LSTM               | TensorFlow / Keras   | Bidirectional, 30-day lookback (off by default — slower to train)        |
| Ensemble           | SciPy SLSQP          | Convex-optimised weighted blend of the other models on validation preds  |

## Methodology

The codebase takes time-series leakage prevention seriously:

- **Chronological splits.** 80 % train / 20 % test by time order, with an inner 85 / 15 split inside the training segment for early stopping. No random shuffling.
- **Return-based target.** Models learn the forward return `(P[t+h] − P[t]) / P[t]`, not the absolute price level. Predicted price is reconstructed at the consumption boundary as `P[t] × (1 + r_pred)`. This sidesteps the tree-extrapolation trap where Random Forest / XGBoost / LightGBM structurally cannot predict above their training maximum.
- **Sentiment look-ahead prevention.** News published after 16:00 UTC on day T is binned to day T + 1; the daily aggregate is then shifted forward by one additional trading day before merging into features. The model only ever sees sentiment that existed at the open of the prediction day.
- **Walk-forward cross-validation.** `TimeSeriesSplit` over the full history; each fold uses its own inner validation slice for early stopping.

## Quick start

Requires Python 3.11+.

```bash
# With uv (recommended — see pyproject.toml)
uv sync

# Or with pip
pip install -e .

# Run the dashboard
streamlit run app.py --server.port 5000
```

Then open <http://localhost:5000>.

## Configuration

| Environment variable | Purpose                                                       | Required?                                       |
| -------------------- | ------------------------------------------------------------- | ----------------------------------------------- |
| `FINNHUB_API_KEY`    | Primary news source via the Finnhub company-news API          | No — falls back to Google News RSS automatically |

A free Finnhub key is available at [finnhub.io](https://finnhub.io). The Google News RSS fallback is keyless and covers global tickers, including TASI `.SR` symbols.

## Project structure

```
app.py                  Streamlit dashboard (six tabs)
data.py                 yfinance ingestion + time-ordered split
features.py             Technical indicators + return-based target
sentiment.py            Finnhub / Google News fetch + VADER scoring
visualizations.py       Plotly chart helpers
models/
    base.py             BasePriceModel abstract interface
    linear.py           Ridge regression baseline
    random_forest.py    Random Forest with percentile intervals
    xgboost_model.py    XGBoost with early stopping
    lgbm_model.py       LightGBM with early stopping
    lstm_model.py       Bidirectional LSTM
    ensemble.py         SLSQP-weighted ensemble
    utils.py            Metrics + walk-forward CV
```

## Tech stack

Streamlit · pandas · NumPy · yfinance · scikit-learn · XGBoost · LightGBM · TensorFlow · Plotly · [`ta`](https://github.com/bukosabino/ta) · VADER · SciPy · Finnhub Python client

## Disclaimer

This dashboard is for educational and research purposes only. Machine-learning models trained on historical price patterns cannot reliably predict future market events; past performance does not indicate future returns. Do not use this tool to make real investment decisions without independent due diligence.
