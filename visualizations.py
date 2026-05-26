import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


COLORS = {
    "actual": "#2196F3",
    "ridge": "#FF9800",
    "rf": "#4CAF50",
    "lstm": "#9C27B0",
    "ensemble": "#F44336",
    "forecast": "#00BCD4",
    "ci": "rgba(0,188,212,0.15)",
    "up": "#26A69A",
    "down": "#EF5350",
}


def plot_price_history(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.75, 0.25],
                        subplot_titles=[f"{ticker} Price History", "Volume"])

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name="Price", increasing_line_color=COLORS["up"],
        decreasing_line_color=COLORS["down"]
    ), row=1, col=1)

    colors = [COLORS["up"] if c >= o else COLORS["down"]
              for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors, opacity=0.7
    ), row=2, col=1)

    fig.update_layout(
        height=550, template="plotly_dark",
        xaxis_rangeslider_visible=False,
        showlegend=False,
        margin=dict(l=0, r=0, t=30, b=0)
    )
    return fig


def plot_technical_indicators(df: pd.DataFrame, indicators: list) -> go.Figure:
    n_rows = 1 + len([i for i in indicators if i in ["RSI", "MACD", "Volume"]])
    row_heights = [0.5] + [0.5 / max(n_rows - 1, 1)] * (n_rows - 1)
    subplot_titles = ["Price & MAs"]
    extra_rows = []
    for ind in indicators:
        if ind == "RSI":
            subplot_titles.append("RSI (14)")
            extra_rows.append("RSI")
        elif ind == "MACD":
            subplot_titles.append("MACD")
            extra_rows.append("MACD")
        elif ind == "Volume":
            subplot_titles.append("Volume")
            extra_rows.append("Volume")

    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True,
                        row_heights=row_heights, subplot_titles=subplot_titles,
                        vertical_spacing=0.05)

    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Close",
                             line=dict(color=COLORS["actual"], width=1.5)), row=1, col=1)

    if "Bollinger Bands" in indicators and "BB_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                                 line=dict(color="rgba(255,165,0,0.5)", width=1), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Lower",
                                 fill="tonexty", fillcolor="rgba(255,165,0,0.08)",
                                 line=dict(color="rgba(255,165,0,0.5)", width=1), showlegend=False), row=1, col=1)

    ma_colors = {"SMA_20": "#FF9800", "SMA_50": "#9C27B0", "SMA_200": "#F44336",
                 "EMA_12": "#00BCD4", "EMA_26": "#8BC34A"}
    if "Moving Averages" in indicators:
        for col, color in ma_colors.items():
            if col in df.columns:
                fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col,
                                         line=dict(color=color, width=1)), row=1, col=1)

    current_row = 2
    for row_type in extra_rows:
        if row_type == "RSI" and "RSI_14" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI",
                                     line=dict(color="#FF9800", width=1.2)), row=current_row, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=current_row, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=current_row, col=1)
            fig.update_yaxes(range=[0, 100], row=current_row, col=1)

        elif row_type == "MACD" and "MACD" in df.columns:
            colors_hist = [COLORS["up"] if v >= 0 else COLORS["down"] for v in df["MACD_hist"].fillna(0)]
            fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="MACD Hist",
                                  marker_color=colors_hist), row=current_row, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                                     line=dict(color="#2196F3", width=1.2)), row=current_row, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal",
                                     line=dict(color="#FF9800", width=1.2)), row=current_row, col=1)

        elif row_type == "Volume":
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                                  marker_color=COLORS["actual"], opacity=0.6), row=current_row, col=1)

        current_row += 1

    fig.update_layout(height=600, template="plotly_dark",
                      xaxis_rangeslider_visible=False,
                      margin=dict(l=0, r=0, t=30, b=0))
    return fig


def plot_predictions(df_actual, predictions_dict: dict, title: str = "Model Predictions") -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_actual.index, y=df_actual["Close"],
        name="Actual", line=dict(color=COLORS["actual"], width=2)
    ))

    color_map = {"Ridge Regression": COLORS["ridge"], "Random Forest": COLORS["rf"],
                 "LSTM Neural Network": COLORS["lstm"], "Ensemble": COLORS["ensemble"]}

    for model_name, preds in predictions_dict.items():
        color = color_map.get(model_name, "#FFFFFF")
        mask = ~np.isnan(preds)
        fig.add_trace(go.Scatter(
            x=df_actual.index[mask], y=preds[mask],
            name=model_name, line=dict(color=color, width=1.5, dash="dot")
        ))

    fig.update_layout(height=450, template="plotly_dark", title=title,
                      margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def plot_forecast(df_actual, forecast_dates, forecast_mean, forecast_lower, forecast_upper,
                  model_name: str, horizon: int) -> go.Figure:
    fig = go.Figure()

    lookback_days = 90
    recent = df_actual.iloc[-lookback_days:]

    fig.add_trace(go.Scatter(
        x=recent.index, y=recent["Close"],
        name="Historical", line=dict(color=COLORS["actual"], width=2)
    ))

    fig.add_trace(go.Scatter(
        x=forecast_dates, y=forecast_upper,
        name="Upper CI", line=dict(width=0),
        showlegend=False, mode="lines"
    ))
    fig.add_trace(go.Scatter(
        x=forecast_dates, y=forecast_lower,
        name="Confidence Interval", fill="tonexty",
        fillcolor=COLORS["ci"], line=dict(width=0), mode="lines"
    ))
    fig.add_trace(go.Scatter(
        x=forecast_dates, y=forecast_mean,
        name=f"{model_name} Forecast",
        line=dict(color=COLORS["forecast"], width=2.5)
    ))

    # Connection line
    last_date = recent.index[-1]
    last_price = recent["Close"].iloc[-1]
    fig.add_trace(go.Scatter(
        x=[last_date, forecast_dates[0]],
        y=[last_price, forecast_mean[0]],
        line=dict(color=COLORS["forecast"], width=1.5, dash="dot"),
        showlegend=False, mode="lines"
    ))

    fig.update_layout(
        height=450, template="plotly_dark",
        title=f"{horizon}-Day Price Forecast ({model_name})",
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_feature_importance(importances: pd.Series, model_name: str, top_n: int = 20) -> go.Figure:
    top = importances.head(top_n).sort_values()
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h",
        marker=dict(color=top.values, colorscale="Viridis")
    ))
    fig.update_layout(height=500, template="plotly_dark",
                      title=f"Top {top_n} Feature Importances ({model_name})",
                      margin=dict(l=0, r=0, t=40, b=0),
                      xaxis_title="Importance", yaxis_title="Feature")
    return fig


def plot_model_comparison(metrics_dict: dict) -> go.Figure:
    models = list(metrics_dict.keys())
    metric_names = ["RMSE", "MAE", "MAPE", "Dir_Acc"]
    colors = [COLORS["ridge"], COLORS["rf"], COLORS["lstm"], COLORS["ensemble"]][:len(models)]

    fig = make_subplots(rows=1, cols=4,
                        subplot_titles=["RMSE", "MAE", "MAPE (%)", "Directional Acc (%)"])

    for col_idx, metric in enumerate(metric_names, 1):
        vals = [metrics_dict[m].get(metric, 0) for m in models]
        fig.add_trace(go.Bar(
            x=models, y=vals,
            name=metric,
            marker_color=colors,
            showlegend=(col_idx == 1)
        ), row=1, col=col_idx)

    fig.update_layout(height=350, template="plotly_dark",
                      margin=dict(l=0, r=0, t=40, b=0),
                      showlegend=False)
    return fig


def plot_returns_distribution(df_actual: pd.DataFrame) -> go.Figure:
    returns = df_actual["Close"].pct_change().dropna() * 100
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=returns, nbinsx=80, name="Daily Returns",
                               marker_color=COLORS["actual"], opacity=0.75))
    mean_r = returns.mean()
    fig.add_vline(x=mean_r, line_dash="dash", line_color="orange",
                  annotation_text=f"Mean: {mean_r:.2f}%")
    fig.update_layout(height=350, template="plotly_dark",
                      title="Distribution of Daily Returns",
                      xaxis_title="Return (%)", yaxis_title="Count",
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def plot_sentiment_gauge(score: float, title: str = "Latest Daily Sentiment") -> go.Figure:
    """Plotly gauge showing a single compound VADER score in [-1, 1]."""
    # Map score to 0-100 scale for the gauge
    gauge_val = (score + 1) / 2 * 100

    if score >= 0.05:
        bar_color = "#26A69A"
        label = "Bullish"
    elif score <= -0.05:
        bar_color = "#EF5350"
        label = "Bearish"
    else:
        bar_color = "#9E9E9E"
        label = "Neutral"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(score, 4),
        title={"text": f"{title}<br><span style='font-size:0.8em;color:{bar_color}'>{label}</span>"},
        delta={"reference": 0, "valueformat": ".3f"},
        number={"valueformat": ".3f"},
        gauge={
            "axis": {"range": [-1, 1], "tickwidth": 1, "tickcolor": "white"},
            "bar": {"color": bar_color},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 2,
            "bordercolor": "#424242",
            "steps": [
                {"range": [-1, -0.05], "color": "rgba(239,83,80,0.15)"},
                {"range": [-0.05, 0.05], "color": "rgba(158,158,158,0.15)"},
                {"range": [0.05, 1], "color": "rgba(38,166,154,0.15)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 2},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=280, template="plotly_dark",
                      margin=dict(l=20, r=20, t=60, b=20))
    return fig


def plot_sentiment_history(sentiment_df, ticker: str) -> go.Figure:
    """Line chart of daily average sentiment with a zero baseline."""
    if sentiment_df is None or sentiment_df.empty:
        fig = go.Figure()
        fig.update_layout(height=280, template="plotly_dark",
                          title="No sentiment data available",
                          margin=dict(l=0, r=0, t=40, b=0))
        return fig

    s = sentiment_df["Daily_Avg_Sentiment"]
    colors = [COLORS["up"] if v >= 0 else COLORS["down"] for v in s]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=s.index, y=s.values,
        marker_color=colors,
        name="Daily Sentiment",
        opacity=0.75,
    ))
    fig.add_hline(y=0, line_color="white", line_width=1, line_dash="dash")
    fig.update_layout(
        height=280, template="plotly_dark",
        title=f"{ticker} — Daily News Sentiment (VADER)",
        xaxis_title="Date", yaxis_title="Compound Score",
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig
