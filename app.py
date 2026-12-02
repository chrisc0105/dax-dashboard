import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="DAX 40 Opportunity Scanner", layout="wide")

# --- SIMPLE PASSWORD PROTECTION ---
def check_password():
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False

    if not st.session_state["authenticated"]:
        st.title("🔒 Private DAX 40 Dashboard")
        pwd = st.text_input("Enter Dashboard Password", type="password")
        # Uses Streamlit Secrets if configured, otherwise defaults to 'dax2026'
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

# --- TECHNICAL ANALYSIS FUNCTIONS ---
def compute_indicators(df):
    # 14-day RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # 20-day Bollinger Bands
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['STD20'] = df['Close'].rolling(window=20).std()
    df['Lower_Band'] = df['SMA20'] - (2 * df['STD20'])
    df['Upper_Band'] = df['SMA20'] + (2 * df['STD20'])

    # 50-day Moving Average & MACD
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    return df

@st.cache_data(ttl=900)  # Caches data for 15 minutes
def analyze_dax():
    results = []
    tickers = list(DAX40_TICKERS.keys())
    data = yf.download(tickers, period="6mo", interval="1d", group_by="ticker", progress=False)

    for ticker in tickers:
        try:
            df = data[ticker].dropna().copy()
            if len(df) < 50:
                continue

            df = compute_indicators(df)
            latest = df.iloc[-1]
            prev = df.iloc[-2]

            price = float(latest['Close'])
            rsi = float(latest['RSI'])
            lower_bb = float(latest['Lower_Band'])
            sma50 = float(latest['SMA50'])
            macd_improving = float(latest['MACD'] - latest['Signal_Line']) > float(prev['MACD'] - prev['Signal_Line'])

            # Distance from 6-month high (Drawdown %)
            high_6m = float(df['High'].max())
            drop_from_high = ((price - high_6m) / high_6m) * 100

            # Scoring Logic: High score = Oversold Low + Reversal Signs
            score = 0
            reasons = []

            if rsi < 35:
                score += 40
                reasons.append(f"Oversold RSI ({rsi:.1f})")
            elif rsi < 45:
                score += 20
                reasons.append(f"Low RSI ({rsi:.1f})")

            if price <= lower_bb * 1.02:
                score += 30
                reasons.append("Near Lower Bollinger Band")

            if macd_improving:
                score += 20
                reasons.append("Momentum Turning Up")

            if price > sma50 and rsi < 45:
                score += 10
                reasons.append("Dip in Uptrend")

            signal = "WAIT / NEUTRAL"
            if score >= 70:
                signal = "STRONG BUY WATCH"
            elif score >= 50:
                signal = "ACCUMULATE / WATCH"

            results.append({
                "Ticker": ticker,
                "Company": DAX40_TICKERS[ticker],
                "Price (€)": round(price, 2),
                "6M Drop (%)": round(drop_from_high, 1),
                "RSI (14d)": round(rsi, 1),
                "Recovery Score": score,
                "Signal": signal,
                "Key Factors": ", ".join(reasons) if reasons else "No extreme low signal"
            })
        except Exception:
            continue

    return pd.DataFrame(results).sort_values(by="Recovery Score", ascending=False)

# --- DASHBOARD UI ---
st.title("🇩🇪 DAX 40 Market Opportunity & Reversal Scanner")
st.caption(f"Data source: Yahoo Finance (15-min delayed Xetra prices) • Last refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M CET')}")

if st.button("🔄 Refresh Market Analysis", type="primary"):
    st.cache_data.clear()
    st.rerun()

with st.spinner("Analyzing 40 DAX stocks, calculating RSI, Bollinger Bands, and momentum..."):
    df_results = analyze_dax()

# Top Metrics
col1, col2, col3 = st.columns(3)
top_pick = df_results.iloc[0]
col1.metric("Top Candidate", f"{top_pick['Company']} ({top_pick['Ticker']})", f"Score: {top_pick['Recovery Score']}/100")
col2.metric("Oversold Stocks (RSI < 35)", len(df_results[df_results["RSI (14d)"] < 35]))
col3.metric("Strong Watch Signals", len(df_results[df_results["Signal"] == "STRONG BUY WATCH"]))

st.divider()

# Main Ranking Table
st.subheader("📊 DAX 40 Ranking (Sorted by 'Buy at a Low' Reversal Score)")
st.dataframe(df_results, use_container_width=True, hide_index=True)

st.divider()

# Deep Dive Section
st.subheader("🔍 Deep-Dive Chart & Recent Company News")
selected_company = st.selectbox(
    "Select a stock to inspect its price floor and recent headlines:",
    options=df_results["Ticker"].tolist(),
    format_func=lambda x: f"{DAX40_TICKERS[x]} ({x})"
)

if selected_company:
    chart_col, news_col = st.columns([2, 1])

    with chart_col:
        hist = yf.download(selected_company, period="6mo", interval="1d", progress=False)
        hist = compute_indicators(hist)

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=hist.index, open=hist['Open'], high=hist['High'],
            low=hist['Low'], close=hist['Close'], name="Price (€)"
        ))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['Lower_Band'], line=dict(color='green', dash='dot'), name="Lower Buy Band"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['SMA50'], line=dict(color='orange'), name="50-Day Trend"))
        fig.update_layout(title=f"{DAX40_TICKERS[selected_company]} - 6 Month Price & Support Bands", xaxis_rangeslider_visible=False, height=450)
        st.plotly_chart(fig, use_container_width=True)

    with news_col:
        st.markdown(f"**Latest Headlines for {DAX40_TICKERS[selected_company]}**")
        try:
            ticker_obj = yf.Ticker(selected_company)
            news_items = ticker_obj.news[:5]
            if news_items:
                for item in news_items:
                    content = item.get("content", item)
                    title = content.get("title", "No title")
                    link = content.get("canonicalUrl", {}).get("url", content.get("link", "#"))
                    st.markdown(f"- [{title}]({link})")
            else:
                st.info("No recent headlines found via Yahoo Finance.")
        except Exception:
            st.info("News feed temporarily unavailable for this ticker.")
