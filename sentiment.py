"""
News fetching and VADER sentiment analysis.

Fetch strategy (tried in order):
  1. Finnhub company-news API  — best quality, requires API key, US/EU coverage
  2. Google News RSS search    — free, no key, global coverage including TASI (.SR)
     Uses the company's long name from yfinance to maximise relevance.

Look-ahead bias prevention rule:
  News published on Day T BEFORE 16:00 UTC → assigned to Day T features.
  News published on Day T AFTER 16:00 UTC  → assigned to Day T+1 features.
  All daily aggregates are then shifted forward by one additional trading day
  so the model only sees sentiment available at the START of the prediction day.
"""

import os
import re
import xml.etree.ElementTree as ET
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import warnings

warnings.filterwarnings("ignore")

MARKET_CLOSE_HOUR = 16        # 16:00 UTC — conservative cut-off for all exchanges
_GNEWS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
    )
}


# ─────────────────────────────────────────────────────────────────────────────
# Finnhub helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_finnhub_key() -> str | None:
    return os.environ.get("FINNHUB_API_KEY")


def _fetch_finnhub(ticker: str, days: int) -> list[dict] | None:
    """Try Finnhub company-news.

    Returns:
      list[dict]  — articles (may be empty list)
      None        — access denied / API error (trigger fallback)
    """
    api_key = _get_finnhub_key()
    if not api_key:
        return None

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    params = {
        "symbol": ticker.upper(),
        "from": start_dt.strftime("%Y-%m-%d"),
        "to": end_dt.strftime("%Y-%m-%d"),
        "token": api_key,
    }
    try:
        resp = requests.get(
            "https://finnhub.io/api/v1/company-news", params=params, timeout=10
        )
        data = resp.json()
        if isinstance(data, list):
            return data          # success (possibly 0 articles)
        # dict response means error (e.g. {"error": "You don't have access..."})
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Google News RSS fallback
# ─────────────────────────────────────────────────────────────────────────────

def _get_company_name(ticker: str) -> tuple[str, str]:
    """Look up the company's long name via yfinance.

    Returns (clean_name, country_hint) where country_hint is used to
    narrow the Google News query for international tickers.
    """
    country_hint = ""
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        name = info.get("longName") or info.get("shortName") or ""
        country = info.get("country", "")
        if country and country not in ("United States", ""):
            country_hint = country

        if name:
            # Strip common legal suffixes to get a cleaner search term
            name = re.sub(
                r"\s+(Inc\.?|Corp\.?|Ltd\.?|LLC|PLC|Co\.?|Company|Group|Holdings?|S\.?A\.?)$",
                "", name, flags=re.IGNORECASE
            ).strip()
            return name, country_hint
    except Exception:
        pass
    # Fallback: strip exchange suffix (8280.SR → 8280)
    suffix = re.search(r"\.([A-Z]+)$", ticker)
    # Map common suffixes to country hints
    _suffix_country = {"SR": "Saudi Arabia", "SE": "Sweden", "L": "UK",
                       "TO": "Canada", "AX": "Australia", "HK": "Hong Kong"}
    if suffix:
        country_hint = _suffix_country.get(suffix.group(1), "")
    return re.sub(r"\.[A-Z]+$", "", ticker), country_hint


def _parse_gnews_feed(resp_content: bytes, cutoff: datetime) -> list[dict]:
    """Parse a Google News RSS response into article dicts."""
    try:
        root = ET.fromstring(resp_content)
    except Exception:
        return []
    articles = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link  = (item.findtext("link")  or "").strip()
        desc  = (item.findtext("description") or "").strip()
        pub   = (item.findtext("pubDate") or "").strip()
        try:
            pub_dt = parsedate_to_datetime(pub).astimezone(timezone.utc)
        except Exception:
            pub_dt = datetime.now(timezone.utc)
        if pub_dt < cutoff:
            continue
        desc_clean = re.sub(r"<[^>]+>", "", desc).strip()
        articles.append({
            "headline": title,
            "summary":  desc_clean,
            "datetime": int(pub_dt.timestamp()),
            "url":      link,
            "source":   "google_news",
        })
    return articles


def _gnews_request(q: str, days: int) -> list[dict]:
    """Single Google News RSS request for query string `q`."""
    encoded = requests.utils.quote(q)
    url = (
        f"https://news.google.com/rss/search?q={encoded}"
        f"&hl=en-US&gl=US&ceid=US:en"
    )
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    try:
        resp = requests.get(url, headers=_GNEWS_HEADERS, timeout=12)
        resp.raise_for_status()
        return _parse_gnews_feed(resp.content, cutoff)
    except Exception:
        return []


def _fetch_google_news(query: str, days: int, country_hint: str = "") -> list[dict]:
    """Fetch articles from Google News RSS using progressive query strategies.

    Strategy (tried in order, stops at first non-empty result):
      1. Exact phrase + country hint  → most specific
      2. Exact phrase only            → drop country noise
      3. Unquoted + country hint      → broader match for international stocks
      4. Unquoted only                → broadest fallback
    """
    strategies = []
    if country_hint:
        strategies.append(f'"{query}" {country_hint}')
    strategies.append(f'"{query}"')
    if country_hint:
        strategies.append(f'{query} {country_hint}')
    strategies.append(query)

    for q in strategies:
        articles = _gnews_request(q, days)
        if articles:
            return articles
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def fetch_news(ticker: str, days: int = 60) -> tuple[list[dict], str]:
    """Fetch recent company news with automatic source selection.

    Strategy:
      1. Finnhub company-news  (requires API key; free tier covers US/EU)
      2. Google News RSS       (free, no key, global — used as fallback)

    Returns (articles, source_label).
    """
    # ── Try Finnhub first ──────────────────────────────────────────────────
    finnhub_result = _fetch_finnhub(ticker, days)
    if finnhub_result is not None and len(finnhub_result) > 0:
        return finnhub_result, "Finnhub"

    # ── Finnhub returned access-denied or 0 articles → Google News RSS ────
    company_name, country_hint = _get_company_name(ticker)
    gnews = _fetch_google_news(company_name, days, country_hint=country_hint)
    return gnews, "Google News RSS"


# ── Backwards-compatible alias used in app.py ─────────────────────────────
def fetch_finnhub_news(ticker: str, days: int = 60) -> list[dict]:
    """Return articles only (drops source label). Kept for compatibility."""
    articles, _ = fetch_news(ticker, days)
    return articles


def get_news_source(ticker: str, days: int = 60) -> str:
    """Return which source was used for this ticker."""
    _, source = fetch_news(ticker, days)
    return source


# ─────────────────────────────────────────────────────────────────────────────
# VADER scoring
# ─────────────────────────────────────────────────────────────────────────────

def score_articles_vader(articles: list[dict]) -> list[dict]:
    """Add a VADER compound score in [-1.0, 1.0] to each article dict."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        sia = SentimentIntensityAnalyzer()
    except ImportError:
        for a in articles:
            a["compound"] = 0.0
        return articles

    for article in articles:
        text = f"{article.get('headline', '')} {article.get('summary', '')}"
        article["compound"] = sia.polarity_scores(text)["compound"]

    return articles


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def build_sentiment_features(
    articles: list[dict],
    trading_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Aggregate per-article sentiment into daily trading-day features.

    Look-ahead bias prevention:
      • Articles published after 16:00 UTC on Day T → binned to Day T+1.
      • Entire daily series is then shifted +1 trading day so the model
        only sees sentiment available at the START of the trading session.

    Returns a DataFrame indexed by `trading_dates` with columns:
      Daily_Avg_Sentiment  — mean VADER compound score (−1 to 1)
      Daily_News_Volume    — article count for that day
    Days with no news are filled with 0.
    """
    _empty = pd.DataFrame(
        {"Daily_Avg_Sentiment": 0.0, "Daily_News_Volume": 0},
        index=trading_dates,
    )
    if not articles:
        return _empty

    records = []
    for a in articles:
        ts = a.get("datetime", 0)
        if not ts:
            continue
        pub_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
        # Post-close news → next calendar day
        if pub_utc.hour >= MARKET_CLOSE_HOUR:
            pub_date = (pub_utc + timedelta(days=1)).date()
        else:
            pub_date = pub_utc.date()
        records.append({"date": pub_date, "compound": a.get("compound", 0.0)})

    if not records:
        return _empty

    raw = pd.DataFrame(records)
    raw["date"] = pd.to_datetime(raw["date"])
    daily = raw.groupby("date").agg(
        Daily_Avg_Sentiment=("compound", "mean"),
        Daily_News_Volume=("compound", "count"),
    )

    sentiment_df = daily.reindex(trading_dates, fill_value=0.0)

    # ── LOOK-AHEAD BIAS PREVENTION ──────────────────────────────────────────
    sentiment_df["Daily_Avg_Sentiment"] = sentiment_df["Daily_Avg_Sentiment"].shift(1).fillna(0.0)
    sentiment_df["Daily_News_Volume"]   = sentiment_df["Daily_News_Volume"].shift(1).fillna(0)

    return sentiment_df


def get_recent_headlines(articles: list[dict], n: int = 5) -> list[dict]:
    """Return the N most recent scored articles sorted by publish time."""
    scored = [a for a in articles if "compound" in a]
    scored.sort(key=lambda a: a.get("datetime", 0), reverse=True)
    return scored[:n]
