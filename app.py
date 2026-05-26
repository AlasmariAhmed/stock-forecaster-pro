import os
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")

from data import fetch_stock_data, get_stock_info, train_test_split_time
from features import build_feature_matrix, compute_technical_features
from models import (
    LinearPriceModel,
    RandomForestPriceModel,
    XGBoostPriceModel,
    LightGBMPriceModel,
    LSTMPriceModel,
    EnsemblePriceModel,
    compute_metrics,
    walk_forward_validation,
)
from visualizations import (
    plot_price_history,
    plot_technical_indicators,
    plot_predictions,
    plot_forecast,
    plot_feature_importance,
    plot_model_comparison,
    plot_returns_distribution,
    plot_sentiment_gauge,
    plot_sentiment_history,
)
from sentiment import (
    fetch_news,
    score_articles_vader,
    build_sentiment_features,
    get_recent_headlines,
)

st.set_page_config(
    page_title="Aman Smart Investing",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Intro / Splash page ──────────────────────────────────────────────────────

if "intro_dismissed" not in st.session_state:
    st.session_state.intro_dismissed = False

if not st.session_state.intro_dismissed:
    import streamlit.components.v1 as _components

    # CSS hides the trigger button before it ever renders — zero height, invisible
    st.markdown("""
<style>
div[data-testid="stButton"] {
    display: none !important;
    height: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
}
</style>
""",
                unsafe_allow_html=True)

    if st.button("x", key="_intro_continue"):
        st.session_state.intro_dismissed = True
        st.rerun()

    # Inject overlay via iframe JS so Markdown parsing never touches the HTML
    _components.html(
        """<!DOCTYPE html><html><head></head><body><script>
(function () {
  var doc = window.parent.document;

  if (!doc.getElementById('aman-intro-style')) {
    var s = doc.createElement('style');
    s.id = 'aman-intro-style';
    s.textContent = [
      '@import url("https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap");',
      'header[data-testid="stHeader"]{display:none!important}',
      'section[data-testid="stSidebar"]{display:none!important}',
      'div[data-testid="stToolbar"]{display:none!important}',
      'div[data-testid="stDecoration"]{display:none!important}',
      '#MainMenu{display:none!important}',
      'footer{display:none!important}',
      'div[data-testid="stButton"]{display:none!important;height:0!important;overflow:hidden!important}',

      /* ── Fullscreen backdrop ── */
      '#aman-intro{position:fixed;inset:0;z-index:99999;display:flex;align-items:center;',
      'justify-content:center;background:#05080f;overflow:hidden;',
      'transition:opacity 0.9s cubic-bezier(.4,0,.2,1);font-family:"Inter",system-ui,sans-serif}',
      '#aman-intro.exit{opacity:0;pointer-events:none}',

      /* ── Aurora blobs ── */
      '.ai-blob{position:absolute;border-radius:50%;filter:blur(90px);pointer-events:none;opacity:0.55}',
      '.ai-blob-1{width:680px;height:680px;left:-120px;top:-180px;',
      'background:radial-gradient(circle,#0047ff 0%,#00c8ff 60%,transparent 80%);',
      'animation:blobDrift1 12s ease-in-out infinite}',
      '.ai-blob-2{width:520px;height:520px;right:-80px;bottom:-140px;',
      'background:radial-gradient(circle,#7000ff 0%,#00c8ff 55%,transparent 78%);',
      'animation:blobDrift2 15s ease-in-out infinite}',
      '.ai-blob-3{width:340px;height:340px;left:55%;top:58%;',
      'background:radial-gradient(circle,#00ffe0 0%,#0047ff 55%,transparent 80%);',
      'animation:blobDrift3 10s ease-in-out infinite;opacity:0.3}',
      '@keyframes blobDrift1{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(60px,40px) scale(1.08)}}',
      '@keyframes blobDrift2{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(-50px,-30px) scale(1.1)}}',
      '@keyframes blobDrift3{0%,100%{transform:translate(-50%,-50%) scale(1)}50%{transform:translate(-50%,-50%) scale(1.15)}}',


      /* ── Glass card ── */
      '.ai-card{position:relative;z-index:2;display:flex;flex-direction:column;align-items:center;',
      'gap:0;padding:56px 72px 52px;border-radius:28px;',
      'background:rgba(255,255,255,0.04);',
      'backdrop-filter:blur(32px) saturate(180%);-webkit-backdrop-filter:blur(32px) saturate(180%);',
      'border:1px solid rgba(255,255,255,0.10);',
      'box-shadow:0 0 0 1px rgba(0,200,255,0.08),0 32px 80px rgba(0,0,0,0.55),inset 0 1px 0 rgba(255,255,255,0.08);',
      'animation:cardIn 0.9s cubic-bezier(.22,1,.36,1) 0.1s both}',
      '@keyframes cardIn{from{opacity:0;transform:translateY(36px) scale(0.97)}to{opacity:1;transform:translateY(0) scale(1)}}',

      /* ── Eyebrow ── */
      '.ai-eyebrow{font-size:0.72rem;font-weight:500;letter-spacing:0.22em;text-transform:uppercase;',
      'color:rgba(0,220,255,0.65);margin-bottom:20px;animation:fadeUp 0.7s ease 0.55s both}',

      /* ── Title with gradient ── */
      '.ai-title{font-size:clamp(1.9rem,4.5vw,3.4rem);font-weight:700;letter-spacing:-0.01em;',
      'text-align:center;line-height:1.12;margin-bottom:12px;',
      'background:linear-gradient(135deg,#ffffff 0%,#a8d8ff 45%,#00c8ff 100%);',
      '-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;',
      'animation:fadeUp 0.7s ease 0.75s both}',

      /* ── Subtitle ── */
      '.ai-sub{font-size:0.9rem;font-weight:400;color:rgba(180,210,255,0.5);',
      'letter-spacing:0.01em;margin-bottom:44px;text-align:center;',
      'animation:fadeUp 0.7s ease 0.9s both}',

      /* ── CTA button ── */
      '.ai-btn{position:relative;display:inline-flex;align-items:center;gap:10px;',
      'padding:14px 36px;border-radius:100px;border:none;cursor:pointer;overflow:hidden;',
      'font-family:"Inter",system-ui,sans-serif;font-size:0.88rem;font-weight:600;',
      'letter-spacing:0.04em;color:#fff;outline:none;',
      'background:linear-gradient(135deg,#0057ff 0%,#00b4ff 100%);',
      'box-shadow:0 4px 24px rgba(0,120,255,0.45),0 1px 0 rgba(255,255,255,0.15) inset;',
      'animation:fadeUp 0.7s ease 1.1s both,btnPulse 3s ease-in-out 2.2s infinite;',
      'transition:transform 0.18s,box-shadow 0.18s}',
      '.ai-btn:hover{transform:translateY(-2px) scale(1.03);',
      'box-shadow:0 8px 36px rgba(0,140,255,0.6),0 1px 0 rgba(255,255,255,0.2) inset}',
      '.ai-btn:active{transform:scale(0.97)}',
      '.ai-btn-shine{position:absolute;inset:0;border-radius:100px;',
      'background:linear-gradient(105deg,transparent 40%,rgba(255,255,255,0.18) 50%,transparent 60%);',
      'transform:translateX(-100%);transition:transform 0.45s}',
      '.ai-btn:hover .ai-btn-shine{transform:translateX(100%)}',
      '.ai-arrow{display:inline-block;transition:transform 0.2s}',
      '.ai-btn:hover .ai-arrow{transform:translateX(4px)}',
      '@keyframes btnPulse{0%,100%{box-shadow:0 4px 24px rgba(0,120,255,0.45)}',
      '50%{box-shadow:0 4px 40px rgba(0,180,255,0.7),0 0 60px rgba(0,120,255,0.2)}}',


      '@keyframes fadeUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}'
    ].join('');
    doc.head.appendChild(s);
  }

  if (!doc.getElementById('aman-intro')) {
    var el = doc.createElement('div');
    el.id = 'aman-intro';

    /* Blobs */
    [1,2,3].forEach(function(i){
      var b = doc.createElement('div');
      b.className = 'ai-blob ai-blob-'+i;
      el.appendChild(b);
    });

    /* Card */
    var card = doc.createElement('div');
    card.className = 'ai-card';

    var eyebrow = doc.createElement('div');
    eyebrow.className = 'ai-eyebrow';
    eyebrow.textContent = 'Welcome to';
    card.appendChild(eyebrow);

    var title = doc.createElement('div');
    title.className = 'ai-title';
    title.textContent = 'Aman Smart Investing';
    card.appendChild(title);

    var sub = doc.createElement('div');
    sub.className = 'ai-sub';
    sub.textContent = 'ML-powered stock forecasting & analysis';
    card.appendChild(sub);

    var btn = doc.createElement('button');
    btn.className = 'ai-btn';

    var shine = doc.createElement('span');
    shine.className = 'ai-btn-shine';
    btn.appendChild(shine);

    var label = doc.createElement('span');
    label.textContent = 'Get Started';
    btn.appendChild(label);

    var arrow = doc.createElement('span');
    arrow.className = 'ai-arrow';
    arrow.textContent = '\u2192';
    btn.appendChild(arrow);

    btn.onclick = function () {
      el.classList.add('exit');
      var introStyle = doc.getElementById('aman-intro-style');
      if (introStyle) introStyle.remove();
      setTimeout(function () {
        if (el.parentNode) el.parentNode.removeChild(el);
        var mains = doc.querySelectorAll('div[data-testid="stButton"] button');
        if (mains.length > 0) { mains[0].click(); }
      }, 870);
    };
    card.appendChild(btn);


    el.appendChild(card);
    doc.body.appendChild(el);
  }

})();
</script></body></html>""",
        height=0,
    )

    st.stop()

# ─── Main app fade-in + global font ──────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Apply Inter only to text-bearing elements — leave icon containers untouched */
html, body,
h1, h2, h3, h4, h5, h6,
p, li, td, th, caption, blockquote,
label, input, textarea, select,
.stMarkdown, .stMarkdown p,
.stButton > button,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
[data-testid="stText"],
[data-testid="stHeading"],
[data-testid="stCaption"],
[data-testid="stCode"],
[data-testid="stSidebarContent"] p,
[data-testid="stSidebarContent"] h1,
[data-testid="stSidebarContent"] h2,
[data-testid="stSidebarContent"] h3,
[data-testid="stSidebarContent"] label,
[data-testid="stSidebarContent"] .stMarkdown,
[data-testid="stTabContent"],
[data-testid="stExpander"] summary,
.stSelectbox label, .stTextInput label,
.stNumberInput label, .stCheckbox label,
.stSlider label, .stRadio label,
.stDataFrame {
    font-family: 'Inter', sans-serif !important;
}

/* Fade-in + de-blur the main page on first render */
.stApp {
    animation: mainFadeIn 0.7s cubic-bezier(.4,0,.2,1) both;
}
@keyframes mainFadeIn {
    from { opacity: 0; filter: blur(12px); }
    to   { opacity: 1; filter: blur(0); }
}

/* ══════════════════════════════════════════════════════════════════════════
   MAIN AREA — ENHANCED COMPONENTS & ANIMATIONS
   ══════════════════════════════════════════════════════════════════════════ */

/* ── Metric cards — frosted glass ── */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(0, 140, 255, 0.13) !important;
    border-radius: 14px !important;
    padding: 1rem 1.15rem 0.85rem !important;
    box-shadow: 0 2px 14px rgba(0, 0, 0, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
    animation: cardPop 0.55s cubic-bezier(.34, 1.56, .64, 1) both !important;
    transition: transform 0.22s ease, box-shadow 0.22s ease,
                border-color 0.22s ease !important;
    position: relative !important;
    overflow: hidden !important;
}
/* cyan accent line along the top edge */
[data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #0070ff 0%, #00c8ff 60%, transparent 100%);
    border-radius: 14px 14px 0 0;
    opacity: 0.85;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-4px) !important;
    box-shadow: 0 12px 36px rgba(0, 100, 255, 0.18),
                inset 0 1px 0 rgba(255, 255, 255, 0.10) !important;
    border-color: rgba(0, 180, 255, 0.30) !important;
}
@keyframes cardPop {
    from { opacity: 0; transform: translateY(18px) scale(0.95); }
    to   { opacity: 1; transform: translateY(0)    scale(1); }
}
/* Staggered entrance delays for the 5 header metrics */
[data-testid="stHorizontalBlock"] > div:nth-child(1) [data-testid="stMetric"] { animation-delay: 0.05s !important; }
[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] { animation-delay: 0.12s !important; }
[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] { animation-delay: 0.19s !important; }
[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] { animation-delay: 0.26s !important; }
[data-testid="stHorizontalBlock"] > div:nth-child(5) [data-testid="stMetric"] { animation-delay: 0.33s !important; }

/* Metric label — small-caps */
[data-testid="stMetricLabel"] p {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    opacity: 0.7 !important;
}
/* Metric value — bold */
[data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em !important;
}

/* ── Tabs — glowing active underline ── */
button[data-testid="stTab"] {
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.5rem 1rem !important;
    transition: background 0.2s, color 0.2s !important;
    position: relative !important;
}
button[data-testid="stTab"]:hover {
    background: rgba(0, 140, 255, 0.07) !important;
}
button[data-testid="stTab"][aria-selected="true"] {
    font-weight: 600 !important;
    background: rgba(0, 120, 255, 0.07) !important;
}
button[data-testid="stTab"][aria-selected="true"]::after {
    content: '';
    position: absolute;
    bottom: 0; left: 12%; right: 12%;
    height: 2px;
    background: linear-gradient(90deg, #0070ff, #00c8ff);
    border-radius: 2px;
    box-shadow: 0 0 10px rgba(0, 180, 255, 0.7);
    animation: tabSlideIn 0.28s cubic-bezier(.4, 0, .2, 1) both;
}
@keyframes tabSlideIn {
    from { transform: scaleX(0.2); opacity: 0; }
    to   { transform: scaleX(1);   opacity: 1; }
}

/* ── Horizontal dividers (---) in main area ── */
[data-testid="stAppViewContainer"] hr,
[data-testid="stMainBlockContainer"] hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(
        90deg,
        transparent 0%,
        rgba(0, 160, 255, 0.28) 25%,
        rgba(0, 200, 255, 0.28) 75%,
        transparent 100%
    ) !important;
    margin: 1.1rem 0 !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    border: 1px solid rgba(255, 255, 255, 0.07) !important;
    border-radius: 12px !important;
    transition: border-color 0.22s !important;
    overflow: hidden !important;
}
[data-testid="stExpander"]:hover {
    border-color: rgba(0, 160, 255, 0.22) !important;
}

/* ── Alert banners — entrance slide ── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    animation: alertSlide 0.35s ease both !important;
}
@keyframes alertSlide {
    from { opacity: 0; transform: translateY(-8px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
}

/* ── Main area buttons — shimmer sweep + lift ── */
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    position: relative !important;
    overflow: hidden !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button::after {
    content: '';
    position: absolute;
    top: 0; left: 0; bottom: 0;
    width: 55%;
    background: linear-gradient(
        90deg,
        transparent,
        rgba(255, 255, 255, 0.16),
        transparent
    );
    transform: translateX(-130%);
    transition: transform 0.42s ease !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button:hover::after {
    transform: translateX(260%);
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.22) !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stButton"] button:active {
    transform: scale(0.97) !important;
}

/* ── Light mode — metric card adjust ── */
html[data-theme="light"] [data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.72) !important;
    border-color: rgba(0, 100, 200, 0.12) !important;
    box-shadow: 0 2px 12px rgba(0, 60, 150, 0.07),
                inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
}
html[data-theme="light"] [data-testid="stMetric"]:hover {
    box-shadow: 0 8px 28px rgba(0, 80, 200, 0.12) !important;
    border-color: rgba(0, 120, 220, 0.25) !important;
}
@media (prefers-color-scheme: light) {
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.72) !important;
        border-color: rgba(0, 100, 200, 0.12) !important;
        box-shadow: 0 2px 12px rgba(0, 60, 150, 0.07),
                    inset 0 1px 0 rgba(255, 255, 255, 0.9) !important;
    }
    [data-testid="stMetric"]:hover {
        box-shadow: 0 8px 28px rgba(0, 80, 200, 0.12) !important;
        border-color: rgba(0, 120, 220, 0.25) !important;
    }
}

/* ══════════════════════════════════════════════════════════════════════════
   SIDEBAR — GLASS PANEL  (dark mode default, light mode overrides at bottom)
   ══════════════════════════════════════════════════════════════════════════ */

/* ── Outer shell ── */
section[data-testid="stSidebar"] {
    background: rgba(8, 12, 28, 0.88) !important;
    backdrop-filter: blur(24px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
    border-right: 1px solid rgba(0, 180, 255, 0.12) !important;
    box-shadow: 4px 0 32px rgba(0, 0, 0, 0.45) !important;
    animation: sidebarSlideIn 0.5s cubic-bezier(.4, 0, .2, 1) both;
}
@keyframes sidebarSlideIn {
    from { transform: translateX(-28px); opacity: 0; }
    to   { transform: translateX(0);     opacity: 1; }
}
section[data-testid="stSidebar"] > div:first-child {
    background: transparent !important;
    padding-top: 1.2rem !important;
}

/* ── Title ── */
section[data-testid="stSidebar"] h1 {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
    background: linear-gradient(135deg, #ffffff 0%, #90d0ff 55%, #00c8ff 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    padding-bottom: 4px !important;
}

/* ── Section headings (###) ── */
section[data-testid="stSidebar"] h3 {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.16em !important;
    text-transform: uppercase !important;
    color: rgba(100, 210, 255, 0.85) !important;
    margin-top: 1.2rem !important;
    margin-bottom: 0.4rem !important;
    padding-bottom: 6px !important;
    border-bottom: 1px solid rgba(0, 180, 255, 0.15) !important;
}

/* ── Horizontal rules ── */
section[data-testid="stSidebar"] hr {
    border: none !important;
    border-top: 1px solid rgba(255, 255, 255, 0.07) !important;
    margin: 0.9rem 0 !important;
}

/* ── All labels & plain text — WHITE, readable ── */
section[data-testid="stSidebar"] label {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    font-size: 0.85rem !important;
    color: rgba(255, 255, 255, 0.88) !important;
    line-height: 1.55 !important;
}

/* ── Caption (Ticker: XXX) ── */
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] small {
    font-size: 0.78rem !important;
    color: rgba(120, 210, 255, 0.85) !important;
}

/* ── Radio (Market selector) ── */
section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 10px !important;
    padding: 4px 6px !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 7px !important;
    padding: 5px 12px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: rgba(255, 255, 255, 0.85) !important;
    transition: background 0.2s !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(0, 150, 255, 0.22) !important;
    color: #ffffff !important;
}

/* ── Selectboxes ── */
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    font-size: 0.88rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:hover {
    border-color: rgba(0, 180, 255, 0.4) !important;
}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div:focus-within {
    border-color: rgba(0, 200, 255, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(0, 180, 255, 0.14) !important;
}

/* ── Text input ── */
section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    font-size: 0.88rem !important;
}
section[data-testid="stSidebar"] [data-testid="stTextInput"] input:focus {
    border-color: rgba(0, 200, 255, 0.6) !important;
    box-shadow: 0 0 0 2px rgba(0, 180, 255, 0.14) !important;
}

/* ── Checkboxes ── */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    padding: 3px 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
    font-size: 0.88rem !important;
    color: #ffffff !important;
}

/* ── Train button ── */
section[data-testid="stSidebar"] [data-testid="stButton"] button {
    background: linear-gradient(135deg, #0057ff 0%, #00b4ff 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    letter-spacing: 0.03em !important;
    padding: 0.6rem 1rem !important;
    box-shadow: 0 4px 20px rgba(0, 120, 255, 0.4) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
    margin-top: 4px !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(0, 140, 255, 0.55) !important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button:active {
    transform: scale(0.97) !important;
}

/* ── Alerts (success / info) ── */
section[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 10px !important;
    font-size: 0.82rem !important;
}

/* ══════════════════════════════════════════════════════════════════════════
   LIGHT MODE OVERRIDES
   Streamlit sets data-theme="light" on <html> when user picks Light theme.
   ══════════════════════════════════════════════════════════════════════════ */
html[data-theme="light"] section[data-testid="stSidebar"] {
    background: rgba(245, 248, 255, 0.92) !important;
    border-right: 1px solid rgba(0, 100, 200, 0.12) !important;
    box-shadow: 4px 0 24px rgba(0, 50, 150, 0.08) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] h1 {
    background: linear-gradient(135deg, #0040cc 0%, #0080e0 60%, #00aaff 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] h3 {
    color: rgba(0, 100, 200, 0.8) !important;
    border-bottom-color: rgba(0, 120, 220, 0.15) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] hr {
    border-top-color: rgba(0, 0, 0, 0.08) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] label {
    color: #111827 !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] .stMarkdown p,
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: rgba(20, 30, 60, 0.82) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
html[data-theme="light"] section[data-testid="stSidebar"] small {
    color: rgba(0, 100, 180, 0.75) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    background: rgba(0, 80, 200, 0.04) !important;
    border-color: rgba(0, 100, 200, 0.12) !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #111827 !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: rgba(0, 100, 220, 0.12) !important;
    color: #0050cc !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background: #ffffff !important;
    border-color: rgba(0, 100, 200, 0.18) !important;
    color: #111827 !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: #ffffff !important;
    border-color: rgba(0, 100, 200, 0.18) !important;
    color: #111827 !important;
}
html[data-theme="light"] section[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
    color: #111827 !important;
}

/* ── Media-query fallback (for Streamlit builds that don't set data-theme) ── */
@media (prefers-color-scheme: light) {
    section[data-testid="stSidebar"] {
        background: rgba(245, 248, 255, 0.92) !important;
        border-right: 1px solid rgba(0, 100, 200, 0.12) !important;
        box-shadow: 4px 0 24px rgba(0, 50, 150, 0.08) !important;
    }
    section[data-testid="stSidebar"] h1 {
        background: linear-gradient(135deg, #0040cc 0%, #0080e0 60%, #00aaff 100%);
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }
    section[data-testid="stSidebar"] h3 {
        color: rgba(0, 100, 200, 0.8) !important;
        border-bottom-color: rgba(0, 120, 220, 0.15) !important;
    }
    section[data-testid="stSidebar"] hr {
        border-top-color: rgba(0, 0, 0, 0.08) !important;
    }
    section[data-testid="stSidebar"] label {
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: rgba(20, 30, 60, 0.82) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] small {
        color: rgba(0, 100, 180, 0.75) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(0, 100, 220, 0.12) !important;
        color: #0050cc !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
        background: #ffffff !important;
        border-color: rgba(0, 100, 200, 0.18) !important;
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stTextInput"] input {
        background: #ffffff !important;
        border-color: rgba(0, 100, 200, 0.18) !important;
        color: #111827 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
        color: #111827 !important;
    }
}
</style>
""",
            unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title(" Aman Smart Investing")
st.sidebar.markdown("---")

_US_PRESETS = {
    "Custom…": "",
    "AAPL – Apple":            "AAPL",
    "MSFT – Microsoft":        "MSFT",
    "GOOGL – Alphabet":        "GOOGL",
    "AMZN – Amazon":           "AMZN",
    "NVDA – NVIDIA":           "NVDA",
    "META – Meta":             "META",
    "TSLA – Tesla":            "TSLA",
    "JPM – JPMorgan Chase":    "JPM",
    "V – Visa":                "V",
    "BRK-B – Berkshire":       "BRK-B",
    "SPY – S&P 500 ETF":       "SPY",
    "QQQ – Nasdaq-100 ETF":    "QQQ",
    "WMT – Walmart":           "WMT",
    "JNJ – Johnson & Johnson": "JNJ",
    "XOM – ExxonMobil":        "XOM",
}

_SA_PRESETS = {
    "Custom…": "",
    "2222.SR – Saudi Aramco":          "2222.SR",
    "1120.SR – Al Rajhi Bank":         "1120.SR",
    "2010.SR – SABIC":                 "2010.SR",
    "7010.SR – STC":                   "7010.SR",
    "4001.SR – Alinma Bank":           "4001.SR",
    "2050.SR – Saudi Electricity":     "2050.SR",
    "4280.SR – Jarir Bookstore":       "4280.SR",
    "1211.SR – Ma'aden":               "1211.SR",
    "7020.SR – Mobily":                "7020.SR",
    "3030.SR – Saudi Kayan":           "3030.SR",
    "2380.SR – Petro Rabigh":          "2380.SR",
    "4030.SR – Thimar":                "4030.SR",
    "1150.SR – Riyad Bank":            "1150.SR",
    "1180.SR – Al Rajhi REIT":         "1180.SR",
    "2350.SR – Saudi Ind. Inv.":       "2350.SR",
}

st.sidebar.markdown("**Market**")
_market = st.sidebar.radio(
    "market_sel", ["🇺🇸  US Market", "🇸🇦  Saudi Market"],
    horizontal=True, label_visibility="collapsed"
)
_presets = _US_PRESETS if "US" in _market else _SA_PRESETS
_default_ticker = "AAPL" if "US" in _market else "2222.SR"

if st.session_state.get("_last_market") != _market:
    st.session_state["_last_market"] = _market
    st.session_state["stock_preset_sel"] = "Custom…"

_sel = st.sidebar.selectbox("Stock", list(_presets.keys()), key="stock_preset_sel")

if _presets[_sel]:
    ticker = _presets[_sel]
    st.sidebar.caption(f"Ticker: **{ticker}**")
else:
    ticker = st.sidebar.text_input(
        "Enter ticker manually", value=_default_ticker, max_chars=12
    ).upper().strip()

period = st.sidebar.selectbox("Data Period", ["1y", "2y", "3y", "5y"], index=1)

# Currency: Saudi market uses the SAR symbol (﷼), US market uses $
_is_saudi = "Saudi" in _market
_curr = "﷼" if _is_saudi else "$"

# Inject the official SAMA Saudi Riyal SVG symbol as a DOM-level replacement.
# A MutationObserver watches every Streamlit re-render and swaps the ﷼
# Unicode character for the real SAMA SVG paths (fill:currentColor = theme-safe).
if _is_saudi:
    import streamlit.components.v1 as _cv1_sar
    _cv1_sar.html("""
<script>
(function() {
  var par = window.parent;
  var doc = par.document;

  var SVG = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1124.14 1256.39' style='height:0.82em;width:auto;vertical-align:middle;display:inline-block;margin-right:5px;fill:currentColor'><path d='M699.62,1113.02h0c-20.06,44.48-33.32,92.75-38.4,143.37l424.51-90.24c20.06-44.47,33.31-92.75,38.4-143.37l-424.51,90.24Z'/><path d='M1085.73,895.8c20.06-44.47,33.32-92.75,38.4-143.37l-330.68,70.33v-135.2l292.27-62.11c20.06-44.47,33.32-92.75,38.4-143.37l-330.68,70.27V66.13c-50.67,28.45-95.67,66.32-132.25,110.99v403.35l-132.25,28.11V0c-50.67,28.44-95.67,66.32-132.25,110.99v525.69l-295.91,62.88c-20.06,44.47-33.33,92.75-38.42,143.37l334.33-71.05v170.26l-358.3,76.14c-20.06,44.47-33.32,92.75-38.4,143.37l375.04-79.7c30.53-6.35,56.77-24.4,73.83-49.24l68.78-101.97v-.02c7.14-10.55,11.3-23.27,11.3-36.97v-149.98l132.25-28.11v270.4l424.53-90.28Z'/></svg>";

  var SKIP = {SCRIPT:1, STYLE:1, NOSCRIPT:1, TEXTAREA:1};

  function process(root) {
    if (!root) return;
    var walker = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT, null, false);
    var nodes = [];
    var n;
    while ((n = walker.nextNode())) {
      if (n.nodeValue && n.nodeValue.indexOf('\uFDFC') !== -1) {
        var p = n.parentNode;
        if (p && !SKIP[p.nodeName] && !p.getAttribute('data-sar')) nodes.push(n);
      }
    }
    nodes.forEach(function(node) {
      var span = doc.createElement('span');
      span.setAttribute('data-sar', '1');
      span.innerHTML = node.nodeValue.replace(/\uFDFC/g, SVG);
      if (node.parentNode) node.parentNode.replaceChild(span, node);
    });
  }

  // Expose process on parent so the observer closure stays valid
  // even after this iframe is recreated on the next Streamlit rerun
  par._sarProcess = process;
  par._sarSVG     = SVG;

  // Debounced full-body scan — triggered by ANY DOM or text change
  var _debTimer = null;
  function schedScan() {
    clearTimeout(_debTimer);
    _debTimer = setTimeout(function() { par._sarProcess(doc.body); }, 80);
  }

  // Fresh pass on every rerun (Streamlit may take up to 600ms to paint)
  setTimeout(function() { par._sarProcess(doc.body); }, 350);
  setTimeout(function() { par._sarProcess(doc.body); }, 700);

  // Register observer only ONCE in parent scope
  if (!par._sarObsActive) {
    par._sarObsActive = true;
    var obs = new MutationObserver(function(mutations) {
      var hasReal = false;
      for (var i = 0; i < mutations.length; i++) {
        var m = mutations[i];
        // Skip mutations caused by our own span insertions
        if (m.type === 'childList') {
          for (var j = 0; j < m.addedNodes.length; j++) {
            var a = m.addedNodes[j];
            if (a.nodeType === 1 && !a.getAttribute('data-sar')) { hasReal = true; break; }
          }
        } else if (m.type === 'characterData') {
          if (m.target.nodeValue && m.target.nodeValue.indexOf('\uFDFC') !== -1) hasReal = true;
        }
        if (hasReal) break;
      }
      if (hasReal) schedScan();
    });
    obs.observe(doc.body, {childList: true, subtree: true, characterData: true});
    par._sarObs = obs;
  } else {
    // Observer already running — just schedule a scan for this rerun's fresh content
    schedScan();
  }
})();
</script>
""", height=0)

st.sidebar.markdown("### Models")
use_linear = st.sidebar.checkbox("Linear (Ridge)", value=True)
use_rf = st.sidebar.checkbox("Random Forest", value=True)
use_xgb = st.sidebar.checkbox("XGBoost", value=True)
use_lgbm = st.sidebar.checkbox("LightGBM", value=True)
use_lstm = st.sidebar.checkbox("LSTM", value=False)
use_ensemble = st.sidebar.checkbox("Ensemble (optimised weights)", value=True)

st.sidebar.markdown("### Forecast Settings")
horizon = st.sidebar.selectbox("Forecast Horizon (days)", [7, 14, 30], index=1)

st.sidebar.markdown("### Technical Indicators")
show_ma = st.sidebar.checkbox("Moving Averages", value=True)
show_bb = st.sidebar.checkbox("Bollinger Bands", value=True)
show_rsi = st.sidebar.checkbox("RSI", value=True)
show_macd = st.sidebar.checkbox("MACD", value=True)
show_volume_chart = st.sidebar.checkbox("Volume", value=False)

st.sidebar.markdown("---")
train_btn = st.sidebar.button("🚀 Train Models & Forecast",
                              use_container_width=True)
if train_btn:
    st.session_state["_jump_to_training"] = True

_has_finnhub = bool(os.environ.get("FINNHUB_API_KEY"))
if _has_finnhub:
    st.sidebar.success("✅ News sentiment: Finnhub + Google News")
else:
    st.sidebar.info(
        "🌐 News sentiment: Google News (add FINNHUB_API_KEY for US coverage)")

st.sidebar.markdown("---")
st.sidebar.markdown("**Risk Disclaimer:** For educational purposes only. "
                    "Not financial advice.")

# ─── Helpers ──────────────────────────────────────────────────────────────────


@st.cache_data(ttl=600)
def load_data(ticker, period):
    return fetch_stock_data(ticker, period)


@st.cache_data(ttl=1800, show_spinner=False)
def load_sentiment(ticker: str, days: int = 60) -> tuple:
    articles, source = fetch_news(ticker, days=days)
    if not articles:
        return [], source
    return score_articles_vader(articles), source


def build_sentiment_df(articles, trading_dates):
    if not articles:
        return None
    return build_sentiment_features(articles, trading_dates)


def format_market_cap(mc, sym="$"):
    if mc is None:
        return "N/A"
    if mc >= 1e12: return f"{sym}{mc/1e12:.2f}T"
    if mc >= 1e9:  return f"{sym}{mc/1e9:.2f}B"
    if mc >= 1e6:  return f"{sym}{mc/1e6:.2f}M"
    return f"{sym}{mc:,.0f}"


def generate_forecast(model,
                      X_full,
                      last_price,
                      horizon_val,
                      model_type="tabular"):
    preds = []
    if model_type == "lstm":
        base_X = X_full.copy()
        for _ in range(horizon_val):
            if len(base_X) < model.lookback:
                break
            # model now predicts a forward return → reconstruct a price
            r = model.predict_future(base_X)
            preds.append(last_price * (1 + r))
            base_X = np.vstack([base_X, base_X[-1:]])
    else:
        last_row = X_full[-1:]
        # model predicts a forward return; predicted price anchors on last_price
        pred_ret = model.predict(last_row)[0]
        delta = last_price * pred_ret
        step = delta / max(horizon_val, 1)
        current = last_price
        for _ in range(horizon_val):
            current = current + step * (1 + np.random.normal(0, 0.002))
            preds.append(current)
    return np.array(preds)


def build_confidence_intervals(forecast_mean, volatility, horizon_val):
    t = np.arange(1, horizon_val + 1)
    sigma = volatility * np.sqrt(t)
    return forecast_mean * (1 - 1.645 * sigma), forecast_mean * (1 +
                                                                 1.645 * sigma)


# ─── Data loading ─────────────────────────────────────────────────────────────

st.title(" Aman Smart Investing — ML Dashboard")

with st.spinner(f"Fetching price data for {ticker}…"):
    try:
        df = load_data(ticker, period)
        info = get_stock_info(ticker)
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

with st.spinner("Fetching news sentiment…"):
    try:
        raw_articles, news_source = load_sentiment(ticker, days=60)
        sentiment_df = build_sentiment_df(raw_articles,
                                          df.index) if raw_articles else None
    except Exception:
        raw_articles, news_source, sentiment_df = [], "unavailable", None

# ─── Header metrics ───────────────────────────────────────────────────────────

last_price = df["Close"].iloc[-1]
prev_price = df["Close"].iloc[-2]
price_change = last_price - prev_price
pct_change = price_change / prev_price * 100
high_52w = df["Close"].rolling(252).max().iloc[-1]
low_52w = df["Close"].rolling(252).min().iloc[-1]
avg_vol = df["Volume"].rolling(20).mean().iloc[-1]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(info.get("name", ticker), f"{_curr}{last_price:.2f}",
          f"{price_change:+.2f} ({pct_change:+.2f}%)")
c2.metric("52W High", f"{_curr}{high_52w:.2f}")
c3.metric("52W Low", f"{_curr}{low_52w:.2f}")
c4.metric("Avg Volume (20d)", f"{avg_vol/1e6:.1f}M")
c5.metric("Market Cap", format_market_cap(info.get("market_cap"), _curr))

st.markdown(f"**Sector:** {info.get('sector','N/A')}  |  "
            f"**Industry:** {info.get('industry','N/A')}  |  "
            f"**Exchange:** {info.get('exchange','N/A')}")
st.markdown("---")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Price & Indicators",
    "🤖 Model Training",
    "🔮 Forecast",
    "📉 Backtesting",
    "📰 Market Sentiment",
    "🔍 Insights",
])

if st.session_state.pop("_jump_to_training", False):
    import streamlit.components.v1 as _cv1
    _cv1.html("""
    <script>
    (function() {
        function clickTrainingTab() {
            var tabs = window.parent.document.querySelectorAll(
                '[data-testid="stTabs"] [data-testid="stTab"]'
            );
            if (tabs && tabs.length >= 2) {
                tabs[1].click();
            } else {
                setTimeout(clickTrainingTab, 80);
            }
        }
        clickTrainingTab();
    })();
    </script>
    """, height=0)

# ─── TAB 1: Price & Indicators ────────────────────────────────────────────────
with tab1:
    st.subheader("Price History")
    st.plotly_chart(plot_price_history(df, ticker), use_container_width=True)

    indicators = []
    if show_ma: indicators.append("Moving Averages")
    if show_bb: indicators.append("Bollinger Bands")
    if show_rsi: indicators.append("RSI")
    if show_macd: indicators.append("MACD")
    if show_volume_chart: indicators.append("Volume")

    st.subheader("Technical Indicators")
    df_ind = compute_technical_features(df)
    st.plotly_chart(plot_technical_indicators(df_ind, indicators),
                    use_container_width=True)

    st.subheader("Returns Distribution")
    st.plotly_chart(plot_returns_distribution(df), use_container_width=True)

    st.subheader("Summary Statistics")
    returns = df["Close"].pct_change().dropna() * 100
    stats = pd.DataFrame({
        "Metric": [
            "Total Return", "Annualized Return", "Volatility (Annual)",
            "Sharpe Ratio (≈)", "Max Drawdown", "Skewness", "Kurtosis"
        ],
        "Value": [
            f"{(df['Close'].iloc[-1]/df['Close'].iloc[0]-1)*100:.2f}%",
            f"{((df['Close'].iloc[-1]/df['Close'].iloc[0])**(252/len(df))-1)*100:.2f}%",
            f"{returns.std()*np.sqrt(252):.2f}%",
            f"{returns.mean()/returns.std()*np.sqrt(252):.2f}",
            f"{((df['Close']/df['Close'].cummax())-1).min()*100:.2f}%",
            f"{returns.skew():.3f}",
            f"{returns.kurtosis():.3f}",
        ],
    })
    st.dataframe(stats, use_container_width=True, hide_index=True)

# ─── TAB 2: Model Training ────────────────────────────────────────────────────
with tab2:
    if not train_btn:
        st.info(
            "Configure settings in the sidebar and click **🚀 Train Models & Forecast** to begin."
        )
    else:
        st.subheader("Training Models")

        if sentiment_df is not None:
            st.success(
                f"Sentiment features active — {len(raw_articles)} articles merged."
            )
        else:
            st.info(
                "No sentiment data — add FINNHUB_API_KEY or wait for Google News results."
            )

        with st.spinner("Engineering features…"):
            data_feat, feature_cols = build_feature_matrix(
                df, horizon=horizon, sentiment_df=sentiment_df)

        X = data_feat[feature_cols].values.astype(np.float32)
        # Train on the FORWARD RETURN, not the absolute price level.
        # Tree models (RF / XGBoost / LightGBM) cannot extrapolate beyond
        # the price range seen in training, so an absolute-price target
        # makes them flat-line near the last seen level. A stationary
        # return target fixes that. Predicted price is reconstructed as
        #     predicted_price = close_anchor * (1 + predicted_return)
        # where close_anchor is the Close at each feature row. Note that
        # close_anchor * (1 + Target_return) == Target exactly, so all
        # downstream metrics/charts stay in the same price units as before.
        y = data_feat["Target_return"].values.astype(np.float32)
        close_anchor = data_feat["Close"].values.astype(np.float32)
        y_price = data_feat["Target"].values.astype(np.float32)  # actual future price

        # 80 % test split, then 85/15 within train for early stopping
        test_split = int(len(X) * 0.80)
        X_train_all, X_test = X[:test_split], X[test_split:]
        y_train_all, y_test = y[:test_split], y[test_split:]
        close_test = close_anchor[test_split:]
        y_test_price = y_price[test_split:]
        test_dates = data_feat.index[test_split:]

        val_split = int(len(X_train_all) * 0.85)
        X_train, X_val = X_train_all[:val_split], X_train_all[val_split:]
        y_train, y_val = y_train_all[:val_split], y_train_all[val_split:]

        trained_models: dict = {}
        metrics_dict: dict = {}
        predictions: dict = {}

        progress = st.progress(0)
        status = st.empty()

        # ── Model list ────────────────────────────────────────────────────────
        model_list = []
        if use_linear:
            model_list.append(("Linear (Ridge)", LinearPriceModel, {}))
        if use_rf:
            model_list.append(("Random Forest", RandomForestPriceModel, {}))
        if use_xgb: model_list.append(("XGBoost", XGBoostPriceModel, {}))
        if use_lgbm: model_list.append(("LightGBM", LightGBMPriceModel, {}))
        if use_lstm:
            model_list.append(("LSTM", LSTMPriceModel, {"epochs": 30}))

        step = 1 / max(len(model_list) + (1 if use_ensemble else 0), 1)
        done = 0.0

        for model_name, ModelCls, kwargs in model_list:
            status.text(f"Training {model_name}…")
            m = ModelCls(**kwargs)
            m.train(X_train, y_train, X_val=X_val, y_val=y_val)

            preds_ret = m.predict(X_test)
            preds_test = close_test * (1.0 + preds_ret)  # return → price
            mask = ~np.isnan(preds_test)
            metrics = compute_metrics(y_test_price[mask], preds_test[mask])

            trained_models[model_name] = m
            metrics_dict[model_name] = metrics
            predictions[model_name] = preds_test

            done += step
            progress.progress(min(done, 0.95))

        # ── Ensemble with optimised weights ───────────────────────────────────
        if use_ensemble and len(trained_models) > 1:
            status.text("Optimising ensemble weights on validation set…")
            ens = EnsemblePriceModel()
            ens.train(X_val, y_val, trained_models=trained_models)

            ens_preds = close_test * (1.0 + ens.predict(X_test))  # return → price
            mask = ~np.isnan(ens_preds)
            ens_metrics = compute_metrics(y_test_price[mask], ens_preds[mask])
            metrics_dict["Ensemble"] = ens_metrics
            predictions["Ensemble"] = ens_preds
            trained_models["Ensemble"] = ens

        progress.progress(1.0)
        status.text("Training complete!")

        # Persist to session state
        st.session_state.update({
            "trained_models": trained_models,
            "metrics_dict": metrics_dict,
            "predictions": predictions,
            "X": X,
            "X_train_all": X_train_all,
            "X_val": X_val,
            "y": y,                   # forward-return target (walk-forward retrains on this)
            "y_test": y_test_price,   # actual future price (Actual-vs-Predicted chart)
            "close_anchor": close_anchor,
            "test_dates": test_dates,
            "feature_cols": feature_cols,
            "data_feat": data_feat,
            "horizon": horizon,
        })

        # ── Metrics table ─────────────────────────────────────────────────────
        st.subheader("Model Performance on Test Set")
        metrics_df = pd.DataFrame(metrics_dict).T.round(4)
        st.dataframe(metrics_df, use_container_width=True)

        st.plotly_chart(plot_model_comparison(metrics_dict),
                        use_container_width=True)

        # ── Optimised ensemble weights ────────────────────────────────────────
        if use_ensemble and "Ensemble" in trained_models:
            ens_obj = trained_models["Ensemble"]
            w = ens_obj.optimised_weights
            if w:
                st.subheader("Ensemble Optimised Weights")
                w_df = pd.DataFrame({
                    "Model":
                    list(w.keys()),
                    "Weight": [f"{v:.4f}" for v in w.values()],
                    "Weight %": [f"{v*100:.1f}%" for v in w.values()]
                })
                st.dataframe(w_df, use_container_width=True, hide_index=True)

        # ── Predictions chart ─────────────────────────────────────────────────
        actual_test = data_feat.iloc[test_split:][["Close"]].copy()
        actual_test.index = test_dates
        st.plotly_chart(
            plot_predictions(actual_test, predictions,
                             "Test Set: Predictions vs Actual"),
            use_container_width=True,
        )

        # ── Feature importance ────────────────────────────────────────────────
        st.subheader("Feature Importance")
        fi_choices = [
            n for n in trained_models if n not in ("LSTM", ) or n == "Ensemble"
        ]
        fi_model_name = st.selectbox("Select model", fi_choices)
        if fi_model_name:
            fi = trained_models[fi_model_name].get_feature_importance(
                feature_cols)
            st.plotly_chart(plot_feature_importance(fi, fi_model_name),
                            use_container_width=True)

# ─── TAB 3: Forecast ──────────────────────────────────────────────────────────
with tab3:
    if "trained_models" not in st.session_state:
        st.info("Train models first using the sidebar button.")
    else:
        trained_models = st.session_state["trained_models"]
        metrics_dict = st.session_state["metrics_dict"]
        horizon_val = st.session_state.get("horizon", horizon)
        X_full = st.session_state["X"]

        last_date = df.index[-1]
        forecast_dates = pd.bdate_range(start=last_date + timedelta(days=1),
                                        periods=horizon_val)
        volatility = df["Close"].pct_change().std()

        # ── Rank models by Directional Accuracy ──────────────────────────────
        dir_acc_scores = {
            name: metrics_dict[name].get("Dir_Acc", 0)
            for name in metrics_dict
        }
        ranked = sorted(dir_acc_scores, key=dir_acc_scores.get, reverse=True)
        top3 = ranked[:3]

        # ── Helper: generate forecast for any named model ─────────────────────
        def _forecast_for(name):
            m = trained_models[name]
            mtype = "lstm" if isinstance(m, LSTMPriceModel) else "tabular"
            if name == "Ensemble":
                ens_obj = trained_models["Ensemble"]
                parts = []
                for cname in ens_obj._model_names:
                    cm = ens_obj._constituent_models[cname]
                    ctype = "lstm" if isinstance(cm,
                                                 LSTMPriceModel) else "tabular"
                    f = generate_forecast(cm, X_full, last_price, horizon_val,
                                          ctype)
                    if len(f) == horizon_val:
                        parts.append(f)
                return (np.average(
                    parts, axis=0, weights=list(ens_obj._weights))
                        if parts else np.full(horizon_val, last_price))
            fc = generate_forecast(m, X_full, last_price, horizon_val, mtype)
            return fc if len(fc) == horizon_val else np.full(
                horizon_val, last_price)

        # ── TOP-3 AVERAGE FORECAST ────────────────────────────────────────────
        st.subheader(f"🏆 Top-3 Model Average — {horizon_val}-Day Forecast")
        st.caption(
            "Ranked by **Directional Accuracy** on the hold-out test set. "
            "Each of the three best models contributes equally to the average."
        )

        # Ranking table
        rank_df = pd.DataFrame([{
            "Rank": i + 1,
            "Model": name,
            "Dir. Accuracy (%)": f"{dir_acc_scores[name]:.1f}%",
            "RMSE": f"{metrics_dict[name].get('RMSE', 0):.4f}",
            "R²": f"{metrics_dict[name].get('R2', 0):.4f}",
        } for i, name in enumerate(ranked)])
        st.dataframe(rank_df.set_index("Rank"), use_container_width=True)

        with st.spinner("Generating Top-3 average forecast…"):
            top3_forecasts = [_forecast_for(n) for n in top3]
            avg_forecast = np.mean(top3_forecasts, axis=0)
            lower_avg, upper_avg = build_confidence_intervals(
                avg_forecast, volatility, horizon_val)

        label_top3 = f"Top-3 Avg ({', '.join(top3)})"
        st.plotly_chart(
            plot_forecast(df, forecast_dates, avg_forecast, lower_avg,
                          upper_avg, label_top3, horizon_val),
            use_container_width=True,
        )

        final_avg = avg_forecast[-1]
        change_avg_pct = (final_avg - last_price) / last_price * 100
        prob_up_avg = np.mean(avg_forecast > last_price) * 100

        ca, cb, cc = st.columns(3)
        ca.metric(f"Top-3 Predicted Price ({horizon_val}d)",
                  f"{_curr}{final_avg:.2f}", f"{change_avg_pct:+.2f}%")
        cb.metric("Probability of Increase", f"{prob_up_avg:.0f}%")
        cc.metric("Forecast Uncertainty (1σ)",
                  f"±{_curr}{(upper_avg[-1] - lower_avg[-1]) / 2:.2f}")

        st.subheader("Forecast Values — Top-3 Average")
        fdf_avg = pd.DataFrame({
            "Date":
            forecast_dates,
            "Forecast Price":
            avg_forecast.round(2),
            "Lower CI (90%)":
            lower_avg.round(2),
            "Upper CI (90%)":
            upper_avg.round(2),
            "Change from Last": (avg_forecast - last_price).round(2),
            "Change %":
            ((avg_forecast - last_price) / last_price * 100).round(2),
        })
        fdf_avg["Direction"] = fdf_avg["Change %"].apply(
            lambda x: "▲ Up" if x > 0 else "▼ Down")
        st.dataframe(fdf_avg.set_index("Date"), use_container_width=True)

        # ── INDIVIDUAL MODEL FORECAST (comparison) ────────────────────────────
        st.markdown("---")
        st.subheader("Compare Individual Model Forecast")
        model_choices = list(trained_models.keys())
        best_model_name = st.selectbox("Select model",
                                       model_choices,
                                       key="fc_single_sel")

        with st.spinner(f"Generating {best_model_name} forecast…"):
            single_fc = _forecast_for(best_model_name)
            lower_s, upper_s = build_confidence_intervals(
                single_fc, volatility, horizon_val)

        st.plotly_chart(
            plot_forecast(df, forecast_dates, single_fc, lower_s, upper_s,
                          best_model_name, horizon_val),
            use_container_width=True,
        )

        final_s = single_fc[-1]
        change_s_pct = (final_s - last_price) / last_price * 100

        cs1, cs2, cs3 = st.columns(3)
        cs1.metric(f"{best_model_name} Price ({horizon_val}d)",
                   f"{_curr}{final_s:.2f}", f"{change_s_pct:+.2f}%")
        cs2.metric("Probability of Increase",
                   f"{np.mean(single_fc > last_price) * 100:.0f}%")
        cs3.metric("Forecast Uncertainty (1σ)",
                   f"±{_curr}{(upper_s[-1] - lower_s[-1]) / 2:.2f}")

        st.warning(
            "⚠️ Forecasts carry significant uncertainty. Not financial advice."
        )

# ─── TAB 4: Backtesting ───────────────────────────────────────────────────────
with tab4:
    if "trained_models" not in st.session_state:
        st.info("Train models first using the sidebar button.")
    else:
        st.subheader("Walk-Forward Backtesting")
        trained_models = st.session_state["trained_models"]
        X_full = st.session_state["X"]
        y_full = st.session_state["y"]
        metrics_dict = st.session_state["metrics_dict"]

        bt_choices = [
            n for n in trained_models if n not in ("LSTM", "Ensemble")
        ]
        if not bt_choices:
            st.info("No tabular models available for backtesting.")
        else:
            n_splits = st.slider("Number of CV Splits", 3, 10, 5)
            bt_model = st.selectbox("Model to Backtest", bt_choices)

            if st.button("Run Backtest"):
                model_map = {
                    "Linear (Ridge)": (LinearPriceModel, {}),
                    "Random Forest": (RandomForestPriceModel, {}),
                    "XGBoost": (XGBoostPriceModel, {}),
                    "LightGBM": (LightGBMPriceModel, {}),
                }
                cls, kwargs = model_map.get(bt_model, (LinearPriceModel, {}))

                with st.spinner("Running walk-forward validation…"):
                    y_true, y_pred = walk_forward_validation(cls,
                                                             X_full,
                                                             y_full,
                                                             n_splits=n_splits,
                                                             **kwargs)
                    bt_metrics = compute_metrics(y_true, y_pred)

                st.subheader("Walk-Forward Results")
                st.dataframe(
                    pd.DataFrame([bt_metrics], index=[bt_model]).round(4),
                    use_container_width=True,
                )

                comp = pd.DataFrame({
                    "Walk-Forward CV":
                    bt_metrics,
                    "Hold-Out Test":
                    metrics_dict.get(bt_model, {}),
                }).T.round(4)
                st.subheader("CV vs Hold-Out Comparison")
                st.caption(
                    "Models now learn the **forward return**. Walk-Forward CV "
                    "RMSE/MAE are therefore in *return* units while Hold-Out "
                    "RMSE/MAE are in *price* units — compare **R²** and "
                    "**Dir. Accuracy** across the two, not RMSE/MAE directly."
                )
                st.dataframe(comp, use_container_width=True)

        st.subheader("Test Set: Actual vs Predicted")
        test_preds = st.session_state.get("predictions", {})
        y_test = st.session_state.get("y_test")
        test_dates = st.session_state.get("test_dates")
        sel_model = st.selectbox("Select model",
                                 list(test_preds.keys()),
                                 key="bt_sel")

        if sel_model in test_preds and y_test is not None:
            preds = test_preds[sel_model]
            mask = ~np.isnan(preds)
            cdf = pd.DataFrame(
                {
                    "Actual": y_test[mask],
                    "Predicted": preds[mask]
                },
                index=test_dates[mask],
            )
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=cdf.index,
                           y=cdf["Actual"],
                           name="Actual",
                           line=dict(color="#2196F3", width=2)))
            fig.add_trace(
                go.Scatter(x=cdf.index,
                           y=cdf["Predicted"],
                           name="Predicted",
                           line=dict(color="#FF9800", width=1.5, dash="dot")))
            fig.update_layout(height=400,
                              template="plotly_dark",
                              margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)

            residuals = cdf["Actual"] - cdf["Predicted"]
            st.subheader("Residuals")
            import plotly.express as px
            fig_r = px.scatter(x=cdf.index,
                               y=residuals,
                               template="plotly_dark",
                               labels={
                                   "x": "Date",
                                   "y": "Residual"
                               },
                               color=residuals,
                               color_continuous_scale="RdYlGn")
            fig_r.add_hline(y=0, line_dash="dash", line_color="white")
            fig_r.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_r, use_container_width=True)

# ─── TAB 5: Market Sentiment ──────────────────────────────────────────────────
with tab5:
    st.subheader("📰 Market Sentiment Analysis")

    source_icon = "📡" if news_source == "Finnhub" else "🌐"
    if raw_articles:
        st.caption(f"{source_icon} News source: **{news_source}** — "
                   f"{len(raw_articles)} articles fetched (last 60 days)")

    if not raw_articles:
        _is_intl = "." in ticker
        if _is_intl:
            st.info(
                f"No English-language news found for **{ticker}** in the last 60 days. "
                "This is common for international (non-US) stocks — Finnhub's free tier "
                "covers US/EU markets only, and English Google News coverage for TASI "
                "stocks can be limited. "
                "The models continue to run normally with sentiment set to neutral (0.0)."
            )
        else:
            st.info(
                f"No news articles found for **{ticker}** in the last 60 days. "
                "Sentiment features are set to neutral (0.0) in the model."
            )
        st.subheader("Sentiment Signal")
        st.plotly_chart(
            plot_sentiment_gauge(0.0, f"Neutral — no news data ({ticker})"),
            use_container_width=True,
        )
    else:
        if sentiment_df is not None and not sentiment_df.empty:
            latest_score = float(
                sentiment_df["Daily_Avg_Sentiment"].dropna().iloc[-1])
            latest_vol = int(
                sentiment_df["Daily_News_Volume"].dropna().iloc[-1])
        else:
            latest_score = 0.0
            latest_vol = 0

        c_gauge, c_stats = st.columns([1, 1])
        with c_gauge:
            st.plotly_chart(
                plot_sentiment_gauge(latest_score,
                                     f"Latest Trading Day ({ticker})"),
                use_container_width=True,
            )
        with c_stats:
            st.markdown("#### Sentiment Summary")
            compounds = [a.get("compound", 0) for a in raw_articles]
            overall_avg = float(np.mean(compounds))
            positive_ct = sum(1 for c in compounds if c > 0.05)
            negative_ct = sum(1 for c in compounds if c < -0.05)
            neutral_ct = len(compounds) - positive_ct - negative_ct
            st.metric("Articles Analysed (60d)", len(raw_articles))
            st.metric("Overall Avg Sentiment", f"{overall_avg:+.4f}")
            cp, cn, cne = st.columns(3)
            cp.metric("Positive", positive_ct)
            cn.metric("Negative", negative_ct)
            cne.metric("Neutral", neutral_ct)
            st.metric("Articles on Latest Day (pre-shift)", latest_vol)

        st.subheader("60-Day Sentiment History")
        if sentiment_df is not None:
            st.plotly_chart(plot_sentiment_history(sentiment_df, ticker),
                            use_container_width=True)

        st.subheader("Top 5 Most Recent Headlines")
        headlines = get_recent_headlines(raw_articles, n=5)
        if headlines:
            with st.expander("View headlines", expanded=True):
                for art in headlines:
                    score = art.get("compound", 0.0)
                    ts = art.get("datetime", 0)
                    pub_date = datetime.fromtimestamp(ts).strftime(
                        "%b %d %Y %H:%M") if ts else "Unknown"
                    color = "#26A69A" if score >= 0.05 else (
                        "#EF5350" if score <= -0.05 else "#9E9E9E")
                    label = "Bullish" if score >= 0.05 else (
                        "Bearish" if score <= -0.05 else "Neutral")
                    url = art.get("url", "#")
                    headline = art.get("headline", "No headline")
                    st.markdown(
                        f"<div style='padding:10px;margin-bottom:8px;border-left:4px solid {color};"
                        f"background:rgba(255,255,255,0.04);border-radius:4px'>"
                        f"<span style='color:{color};font-weight:bold;font-size:0.8em'>"
                        f"[{label} {score:+.3f}]</span> &nbsp;"
                        f"<span style='font-size:0.9em'><a href='{url}' target='_blank' "
                        f"style='color:inherit;text-decoration:none'>{headline}</a></span><br>"
                        f"<span style='color:#888;font-size:0.75em'>{pub_date}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        st.markdown("---")
        st.caption(
            "**Look-ahead bias prevention:** News published after 16:00 UTC on Day T → "
            "assigned to Day T+1 features. All daily sentiment is then shifted forward "
            "one trading day before merging with price data.")

# ─── TAB 6: Insights ──────────────────────────────────────────────────────────
with tab6:
    st.subheader("Market Insights & Signals")

    df_ind = compute_technical_features(df)
    rsi = df_ind["RSI_14"].iloc[-1] if "RSI_14" in df_ind else None
    macd = df_ind["MACD"].iloc[-1] if "MACD" in df_ind else None
    macd_sig = df_ind["MACD_signal"].iloc[
        -1] if "MACD_signal" in df_ind else None
    sma20 = df_ind["SMA_20"].iloc[-1] if "SMA_20" in df_ind else None
    sma50 = df_ind["SMA_50"].iloc[-1] if "SMA_50" in df_ind else None
    sma200 = df_ind["SMA_200"].iloc[-1] if "SMA_200" in df_ind else None
    bb_pct = df_ind["BB_pct"].iloc[-1] if "BB_pct" in df_ind else None
    vol_ratio = df_ind["Volume_ratio"].iloc[
        -1] if "Volume_ratio" in df_ind else None

    signals = []

    if rsi is not None:
        if rsi > 70:
            signals.append(
                ("🔴 RSI Overbought",
                 f"RSI = {rsi:.1f} (>70). Potential reversal.", "warning"))
        elif rsi < 30:
            signals.append(
                ("🟢 RSI Oversold", f"RSI = {rsi:.1f} (<30). Potential bounce.",
                 "success"))
        else:
            signals.append(("🟡 RSI Neutral",
                            f"RSI = {rsi:.1f}. No extreme condition.", "info"))

    if macd is not None and macd_sig is not None:
        if macd > macd_sig:
            signals.append(
                ("🟢 MACD Bullish",
                 f"MACD ({macd:.3f}) > Signal ({macd_sig:.3f}).", "success"))
        else:
            signals.append(
                ("🔴 MACD Bearish",
                 f"MACD ({macd:.3f}) < Signal ({macd_sig:.3f}).", "warning"))

    if sma20 and sma50:
        if last_price > sma20 > sma50:
            signals.append(
                ("🟢 Price Above MAs",
                 "Price > SMA20 > SMA50. Short-term uptrend.", "success"))
        elif last_price < sma20 < sma50:
            signals.append(
                ("🔴 Price Below MAs",
                 "Price < SMA20 < SMA50. Short-term downtrend.", "warning"))

    if sma200:
        tag = "🟢 Above 200-SMA" if last_price > sma200 else "🔴 Below 200-SMA"
        msg = (
            f"Price ({_curr}{last_price:.2f}) {'above' if last_price > sma200 else 'below'} "
            f"200-SMA ({_curr}{sma200:.2f}).")
        signals.append(
            (tag, msg, "success" if last_price > sma200 else "warning"))

    if bb_pct is not None:
        if bb_pct > 0.9:
            signals.append(
                ("🔴 Near Upper BB",
                 f"BB%: {bb_pct:.2f}. Potential resistance.", "warning"))
        elif bb_pct < 0.1:
            signals.append(
                ("🟢 Near Lower BB", f"BB%: {bb_pct:.2f}. Potential support.",
                 "success"))

    if vol_ratio is not None:
        if vol_ratio > 1.5:
            signals.append(
                ("📊 High Volume", f"Volume {vol_ratio:.1f}x 20d avg.", "info"))
        elif vol_ratio < 0.5:
            signals.append(
                ("📊 Low Volume", f"Volume {vol_ratio:.1f}x 20d avg.", "info"))

    if raw_articles and sentiment_df is not None:
        ls = float(sentiment_df["Daily_Avg_Sentiment"].dropna().iloc[-1])
        if ls >= 0.05:
            signals.append(("🟢 Positive News Sentiment",
                            f"Latest: {ls:+.3f}. Bullish flow.", "success"))
        elif ls <= -0.05:
            signals.append(("🔴 Negative News Sentiment",
                            f"Latest: {ls:+.3f}. Bearish flow.", "warning"))
        else:
            signals.append(("🟡 Neutral News Sentiment",
                            f"Latest: {ls:+.3f}. No signal.", "info"))

    for title, msg, sig_type in signals:
        if sig_type == "success": st.success(f"**{title}** — {msg}")
        elif sig_type == "warning": st.warning(f"**{title}** — {msg}")
        else: st.info(f"**{title}** — {msg}")

    st.subheader("Recent Price Data")
    recent = df_ind[[
        "Close", "SMA_20", "SMA_50", "RSI_14", "MACD", "BB_pct", "Volume_ratio"
    ]].tail(20).copy()
    recent.index = recent.index.strftime("%Y-%m-%d")
    st.dataframe(recent.round(3), use_container_width=True)

    if "metrics_dict" in st.session_state:
        st.subheader("Model Accuracy Summary")
        md = st.session_state["metrics_dict"]
        best_rmse = min(md, key=lambda m: md[m].get("RMSE", float("inf")))
        best_dir = max(md, key=lambda m: md[m].get("Dir_Acc", 0))
        ca, cb = st.columns(2)
        ca.info(f"**Best RMSE:** {best_rmse} — {md[best_rmse]['RMSE']:.4f}")
        cb.info(
            f"**Best Dir. Accuracy:** {best_dir} — {md[best_dir]['Dir_Acc']:.1f}%"
        )

    st.markdown("---")
    st.markdown(
        "**⚠️ Risk Warning:** This dashboard is for educational purposes only. "
        "ML models are trained on historical patterns and cannot predict future events. "
        "Always conduct due diligence before making investment decisions.")
