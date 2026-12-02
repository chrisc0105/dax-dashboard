import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="DAX 40 Pro Scanner v3.0", layout="wide")

# --- SIMPLE PASSWORD PROTECTION ---
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("🔒 Private DAX 40 Dashboard")
        pwd = st.text_input("Enter Dashboard Password", type="password")
        correct_pwd = st.secrets.get("DASHBOARD_PASSWORD", "dax2026")
        if st.button("Login"):
            if pwd == correct_pwd:
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        return False
    return True

if not check_password():
    st.stop()

# --- DAX 40 TICKER LIST (XETRA .DE) ---
DAX40_TICKERS = {
    "ADS.DE": "Adidas", "AIR.DE": "Airbus", "ALV.DE": "Allianz",
    "BAS.DE": "BASF", "BAYN.DE": "Bayer", "BEI.DE": "Beiersdorf",
    "BMW.DE": "BMW", "BNR.DE": "Brenntag", "CBK.DE": "Commerzbank",
    "CON.DE": "Continental", "1COV.DE": "Covestro", "DTG.DE": "Daimler Truck",
    "DBK.DE": "Deutsche Bank", "DB1.DE": "Deutsche Börse", "DHL.DE": "DHL Group",
    "DTE.DE": "Deutsche Telekom", "EOAN.DE": "E.ON", "FRE.DE": "Fresenius",
    "HNR1.DE": "Hannover Rück", "HEI.DE": "Heidelberg Materials", "HEN3.DE": "Henkel",
    "IFX.DE": "Infineon", "MBG.DE": "Mercedes-Benz", "MRK.DE": "Merck",
    "MTX.DE": "MTU Aero Engines", "MUV2.DE": "Munich Re", "P911.DE": "Porsche AG",
    "PAH3.DE": "Porsche SE", "QIA.DE": "Qiagen", "RHM.DE": "Rheinmetall",
    "RWE.DE": "RWE", "SAP.DE": "SAP", "SRT3.DE": "Sartorius",
    "SIE.DE": "Siemens", "ENR.DE": "Siemens Energy", "SHL.DE": "Siemens Healthineers",
    "SY1.DE": "Symrise", "VOW3.DE": "Volkswagen", "VNA.DE": "Vonovia",
    "ZAL.DE": "Zalando"
}

# --- SIDEBAR: CUSTOM STRATEGY & RISK CONTROLS ---
st.sidebar.header("⚙️ Strategy & Risk Settings")

horizon = st.sidebar.radio(
    "Holding Horizon",
    ["Swing Trade (1–3 Weeks)", "Position Hold (1–6 Months)"],
    help="Swing prioritizes sharp oversold bounces and volume spikes; Position weighs 52-week value and fundamentals higher."
)

default_rsi = 35 if "Swing" in horizon else 42
rsi_threshold = st.sidebar.slider("Oversold RSI Threshold (<)", min_value=20, max_value=55, value=default_rsi)
min_upside = st.sidebar.slider("Min. Analyst Target Upside (%)", min_value=-10, max_value=40, value=5)
max_pe = st.sidebar.slider("Max P/E Ratio Filter (0 = Ignore)", min_value=0, max_value=60, value=0)
avoid_earnings = st.sidebar.checkbox("Exclude Stocks Reporting Earnings in < 7 Days", value=True, help="Protects against sudden earnings-day price gaps.")
require_macro_ok = st.sidebar.checkbox("Warn if DAX Index is below 50-Day Trend", value=True)

if st.sidebar.button("🔄 Force Refresh All Data", type="primary"):
    st.cache_data.clear()
    st.rerun()

# --- MACROECONOMIC & REGIONAL DATA ---
@st.cache_data(ttl=900)
def fetch_macro_context():
    macro_tickers = ["^GDAXI", "EURUSD=X", "^STOXX50E"]
    macro_data = yf.download(macro_tickers, period="3mo", interval="1d", group_by="ticker", progress=False)
    summary = {}
    for sym in macro_tickers:
        try:
            df_m = macro_data[sym].dropna()
            curr = float(df_m['Close'].iloc[-1])
            prev = float(df_m['Close'].iloc[-2])
            sma50 = float(df_m['Close'].rolling(50).mean().iloc[-1])
            chg = ((curr - prev) / prev) * 100
            summary[sym] = {"price": curr, "chg": chg, "above_50d": curr >= sma50}
        except Exception:
            summary[sym] = {"price": None, "chg": 0.0, "above_50d": True}
    return summary

# --- TECHNICAL INDICATORS ---
def compute_indicators(df):
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['STD20'] = df['Close'].rolling(window=20).std()
    df['Lower_Band'] = df['SMA20'] - (2 * df['STD20'])
    df['Upper_Band'] = df['SMA20'] + (2 * df['STD20'])

    df['SMA50'] = df['Close'].rolling(window=50).mean()
    df['SMA200'] = df['Close'].rolling(window=200).mean()

    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Volume Spike Ratio (Today vs 20-Day Average)
    df['Vol_SMA20'] = df['Volume'].rolling(window=20).mean()
    df['Vol_Ratio'] = df['Volume'] / df['Vol_SMA20']
    return df

# --- NEWS SENTIMENT ANALYZER ---
def score_headline_sentiment(headlines):
    pos_words = ["upgrade", "beat", "beats", "surge", "growth", "profit", "record", "buy", "raise", "raises", "strong", "dividend", "expansion", "deal", "outperform"]
    neg_words = ["downgrade", "miss", "misses", "warning", "cut", "cuts", "lawsuit", "probe", "investigation", "drop", "slump", "loss", "weak", "recall", "fine", "layoff"]
    score = 0
    for h in headlines:
        hl = h.lower()
        score += sum(1 for w in pos_words if w in hl)
        score -= sum(1 for w in neg_words if w in hl)
    if score > 0:
        return "Positive 🟢", score
    elif score < 0:
        return "Caution 🔴", score
    return "Neutral ⚪", 0

# --- FUNDAMENTALS, EARNINGS & NEWS CACHE ---
@st.cache_data(ttl=1800)
def fetch_fundamentals_and_events(tickers):
    fund_dict = {}
    now_ts = datetime.now(timezone.utc).timestamp()

    for t in tickers:
        try:
            tk = yf.Ticker(t)
            info = tk.info
            pe = info.get("trailingPE", None)
            div_yield = info.get("dividendYield", None)
            target_mean = info.get("targetMeanPrice", None)
            sector = info.get("sector", "European Equities")

            # Earnings Timestamp Check
            earn_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            days_to_earn = None
            earn_str = "N/A"
            if earn_ts:
                diff_days = int((float(earn_ts) - now_ts) / 86400)
                if diff_days >= -1:
                    days_to_earn = diff_days
                    earn_dt = datetime.fromtimestamp(float(earn_ts), tz=timezone.utc).strftime("%b %d")
                    earn_str = f"{earn_dt} ({diff_days}d)" if diff_days >= 0 else "Today"

            # Headlines & Sentiment
            headlines = []
            try:
                news_items = tk.news[:5]
                for item in news_items:
                    content = item.get("content", item)
                    if content.get("title"):
                        headlines.append(content["title"])
            except Exception:
                pass

            mood_label, mood_val = score_headline_sentiment(headlines)

            fund_dict[t] = {
                "pe": round(float(pe), 1) if pe else None,
                "div": round(float(div_yield) * 100, 2) if div_yield else 0.0,
                "target": float(target_mean) if target_mean else None,
                "sector": sector,
                "days_to_earn": days_to_earn,
                "earn_str": earn_str,
                "mood_label": mood_label,
                "mood_val": mood_val,
                "top_headline": headlines[0] if headlines else None
            }
        except Exception:
            fund_dict[t] = {
                "pe": None, "div": 0.0, "target": None, "sector": "European Equities",
                "days_to_earn": None, "earn_str": "N/A", "mood_label": "Neutral ⚪",
                "mood_val": 0, "top_headline": None
            }
    return fund_dict

# --- GENERATE RATIONALE PARAGRAPH ---
def build_candidate_paragraph(row, dax_bullish):
    company = row["Company"]
    ticker = row["Ticker"]
    price = row["Price (€)"]
    drop = abs(row["6M Drop (%)"])
    rsi = row["RSI (14d)"]
    pos_52w = row["52W Pos (%)"]
    vol_ratio = row["Vol Ratio"]
    pe = row["P/E"]
    div_pct = row["Div (%)"]
    upside = row["Target Upside (%)"]
    earn_str = row["Next Earnings"]
    headline = row["Top Headline"]
    drivers = row["Key Drivers"]

    # 1. Technical Low & Volume Exhaustion
    vol_note = f" alongside a **{vol_ratio:.1f}x volume spike** suggesting seller exhaustion" if vol_ratio >= 1.4 else ""
    tech_text = (
        f"**{company} ({ticker})** is trading at **€{price:.2f}** (**{drop:.1f}% below its 6-month high** and in the "
        f"**{pos_52w:.0f}th percentile** of its 52-week range) with a 14-day RSI of **{rsi:.1f}**{vol_note}."
    )

    # 2. Valuation & Momentum Thesis
    fund_parts = []
    if not pd.isna(upside) and upside > 0:
        fund_parts.append(f"analyst targets project **{upside:+.1f}% upside**")
    if not pd.isna(pe) and pe > 0:
        fund_parts.append(f"a **{pe:.1f}x P/E valuation**")
    if div_pct > 0:
        fund_parts.append(f"a **{div_pct:.2f}% dividend yield**")

    if fund_parts:
        joined_fund = ", ".join(fund_parts[:-1]) + (" and " if len(fund_parts) > 1 else "") + fund_parts[-1]
        fund_text = f"The rebound thesis is supported by **{drivers.lower()}**, backed fundamentally by {joined_fund}."
    else:
        fund_text = f"Its recovery setup is anchored by **{drivers.lower()}**."

    # 3. Macro, Earnings & News Guardrail
    earn_warning = f" ⚠️ Note: earnings are scheduled for **{earn_str}**, which may increase short-term volatility." if row["Earnings Risk"] else ""
    macro_note = (
        "Regional DAX 40 momentum is supportive"
        if dax_bullish
        else "With the broader DAX 40 below its 50-day trend, staggered entry sizing is advisable"
    )
    if headline:
        news_text = f"{macro_note}; review the latest headline (*\"{headline}\"*) before executing.{earn_warning}"
    else:
        news_text = f"{macro_note}; confirm company filings in the deep-dive panel below.{earn_warning}"

    return f"{tech_text} {fund_text} {news_text}"
