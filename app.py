import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone

st.set_page_config(page_title="DAX 40 & European Blue-Chip Scanner v5.0", layout="wide")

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
    "ZAL.DE": "Zalando", "HO.PA": "Thales (Euronext Paris)"
}

st.sidebar.header("⚙️ Strategy & Risk Settings")
horizon = st.sidebar.radio("Holding Horizon", ["Swing Trade (1–3 Weeks)", "Position Hold (1–6 Months)"])
default_rsi = 42 if "Swing" in horizon else 46
rsi_threshold = st.sidebar.slider("Pullback RSI Ceiling (<)", 25, 60, default_rsi, help="Looks for stocks recovering from a dip without waiting in dead money.")
min_upside = st.sidebar.slider("Min. Analyst Target Upside (%)", -10, 40, 5)
max_pe = st.sidebar.slider("Max P/E Ratio Filter (0 = Ignore)", 0, 60, 0)
avoid_earnings = st.sidebar.checkbox("Exclude Stocks Reporting Earnings in < 7 Days", value=True)
require_uptrend_reclaim = st.sidebar.checkbox("Strict Reversal Filter (Require Price > 20d SMA & Rising Momentum)", value=True, help="Blocks stocks like DBK.DE that have been bleeding for a month and haven't reclaimed their 20-day moving average yet.")
require_macro_ok = st.sidebar.checkbox("Warn if DAX Index is below 50-Day Trend", value=True)
account_size = 10000
risk_per_trade_pct = 1.5

if st.sidebar.button("🔄 Force Refresh All Data", type="primary"):
    st.cache_data.clear()
    st.rerun()

@st.cache_data(ttl=900)
def fetch_macro_context():
    macro_tickers = ["^GDAXI", "EURUSD=X", "^STOXX50E"]
    macro_data = yf.download(macro_tickers, period="6mo", interval="1d", group_by="ticker", progress=False)
    summary = {}
    for sym in macro_tickers:
        try:
            df_m = macro_data[sym].dropna()
            curr = float(df_m['Close'].iloc[-1])
            prev = float(df_m['Close'].iloc[-2])
            sma50 = float(df_m['Close'].rolling(50).mean().iloc[-1])
            ret_3m = ((curr - float(df_m['Close'].iloc[-63])) / float(df_m['Close'].iloc[-63])) * 100 if len(df_m) >= 63 else 0.0
            chg = ((curr - prev) / prev) * 100
            summary[sym] = {"price": curr, "chg": chg, "above_50d": curr >= sma50, "ret_3m": ret_3m}
        except Exception:
            summary[sym] = {"price": None, "chg": 0.0, "above_50d": True, "ret_3m": 0.0}
    return summary

def compute_indicators(df):
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + (gain / loss)))
    df['SMA10'] = df['Close'].rolling(window=10).mean()
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    df['Lower_Band'] = df['SMA20'] - (2 * df['Close'].rolling(window=20).std())
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    df['SMA200'] = df['Close'].rolling(window=200).mean()
    df['MACD'] = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['Vol_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
    return df

def score_headline_sentiment(headlines):
    pos = ["upgrade", "beat", "beats", "surge", "growth", "profit", "record", "buy", "raise", "strong", "dividend", "deal", "contract", "order"]
    neg = ["downgrade", "miss", "warning", "cut", "lawsuit", "probe", "drop", "slump", "loss", "weak", "recall", "fine", "layoff", "tariff"]
    score = sum(sum(1 for w in pos if w in h.lower()) - sum(1 for w in neg if w in h.lower()) for h in headlines)
    return ("Positive 🟢", score) if score > 0 else (("Caution 🔴", score) if score < 0 else ("Neutral ⚪", 0))

@st.cache_data(ttl=1800)
def fetch_fundamentals_and_events(tickers):
    fund_dict = {}
    now_ts = datetime.now(timezone.utc).timestamp()
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            info = tk.info
            pe, div_y, target = info.get("trailingPE"), info.get("dividendYield"), info.get("targetMeanPrice")
            earn_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            days_to_earn, earn_str = None, "N/A"
            if earn_ts:
                diff = int((float(earn_ts) - now_ts) / 86400)
                if diff >= -1:
                    days_to_earn = diff
                    earn_str = f"{datetime.fromtimestamp(float(earn_ts), tz=timezone.utc).strftime('%b %d')} ({diff}d)" if diff >= 0 else "Today"
            headlines = [item.get("content", item).get("title") for item in (tk.news[:5] if tk.news else []) if item.get("content", item).get("title")]
            mood_label, mood_val = score_headline_sentiment(headlines)
            fund_dict[t] = {
                "pe": round(float(pe), 1) if pe else None,
                "div": round(float(div_y) * 100, 2) if div_y else 0.0,
                "target": float(target) if target else None,
                "days_to_earn": days_to_earn, "earn_str": earn_str,
                "mood_label": mood_label, "mood_val": mood_val,
                "top_headline": headlines[0] if headlines else None
            }
        except Exception:
            fund_dict[t] = {"pe": None, "div": 0.0, "target": None, "days_to_earn": None, "earn_str": "N/A", "mood_label": "Neutral ⚪", "mood_val": 0, "top_headline": None}
    return fund_dict

def build_candidate_paragraph(row, dax_bullish):
    vol_note = f" on **{row['Vol Ratio']:.1f}x average volume**" if row["Vol Ratio"] >= 1.3 else ""
    rs_note = f"outperforming the DAX by **{row['Rel Strength (%)']:+.1f}%** over 3 months" if row["Rel Strength (%)"] > 0 else f"trailing the DAX by **{abs(row['Rel Strength (%)']):.1f}%** over 3 months"
    tech = f"**{row['Company']} ({row['Ticker']})** is at **€{row['Price (€)']:.2f}** (**{abs(row['6M Drop (%)']):.1f}% below its 6M high**, **1M change: {row['1M Chg (%)']:+.1f}%**) with RSI **{row['RSI (14d)']:.1f}**{vol_note}, {rs_note}."
    parts = []
    if not pd.isna(row["Target Upside (%)"]) and row["Target Upside (%)"] > 0:
        parts.append(f"analyst targets imply **{row['Target Upside (%)']:+.1f}% upside**")
    if not pd.isna(row["P/E"]) and row["P/E"] > 0:
        parts.append(f"a **{row['P/E']:.1f}x P/E**")
    if row["Div (%)"] > 0:
        parts.append(f"a **{row['Div (%)']:.2f}% dividend**")
    fund = f"Its active uptrend recovery is backed by **{row['Key Drivers'].lower()}** and {', '.join(parts)}." if parts else f"Its active recovery is driven by **{row['Key Drivers'].lower()}**."
    macro_note = "Regional DAX 40 trend is supportive" if dax_bullish else "DAX 40 is below its 50-day trend, so scale in gradually"
    head = f"; verify latest headline (*\"{row['Top Headline']}\"*) before entering." if row["Top Headline"] else "; check news below before entering."
    return f"{tech} {fund} {macro_note}{head}"
@st.cache_data(ttl=900)
def analyze_dax(rsi_limit, is_swing, dax_3m_ret):
    tickers = list(DAX40_TICKERS.keys())
    price_data = yf.download(tickers, period="5y", interval="1d", group_by="ticker", progress=False)
    fundamentals = fetch_fundamentals_and_events(tickers)
    results = []
    for ticker in tickers:
        try:
            df = compute_indicators(price_data[ticker].dropna().copy())
            if len(df) < 200:
                continue
            latest, prev, prev2 = df.iloc[-1], df.iloc[-2], df.iloc[-3]
            price = float(latest['Close'])
            rsi, prev_rsi, prev2_rsi = float(latest['RSI']), float(prev['RSI']), float(prev2['RSI'])
            sma10, sma20 = float(latest['SMA10']), float(latest['SMA20'])
            prev_sma20 = float(df['SMA20'].iloc[-6])
            sma50, sma200 = float(latest['SMA50']), float(latest['SMA200'])
            vol_ratio = float(latest['Vol_Ratio']) if not np.isnan(latest['Vol_Ratio']) else 1.0

            # Multi-Day Reversal & Slope Checks
            above_10 = price > sma10
            above_20 = price > sma20
            above_50 = price > sma50
            above_200 = price > sma200
            sma20_rising = sma20 > prev_sma20
            rsi_rising_2d = (rsi > prev_rsi) and (prev_rsi >= prev2_rsi)
            macd_bullish = float(latest['MACD']) > float(latest['Signal_Line'])
            macd_improving = float(latest['MACD'] - latest['Signal_Line']) > float(prev['MACD'] - prev['Signal_Line'])

            # Higher Low Structure Check (Recent 5d low > Prior 15d low)
            low_recent_5d = float(df['Low'].tail(5).min())
            low_prior_15d = float(df['Low'].iloc[-20:-5].min())
            higher_low = low_recent_5d > low_prior_15d

            # 1-Month (21-day) Return Check (Catches 1-month losing streaks like DBK.DE)
            ret_1m = ((price - float(df['Close'].iloc[-21])) / float(df['Close'].iloc[-21])) * 100
            still_bleeding_1m = (ret_1m < -2.0) and (not above_20)

            # Strict Reversal Gate: Must reclaim 20d SMA or 50d SMA with positive momentum
            has_confirmed_uptrend = (above_20 and (rsi > prev_rsi or macd_improving)) or (above_50 and above_10)

            low_5y, high_5y = float(df['Low'].min()), float(df['High'].max())
            pos_5y = ((price - low_5y) / (high_5y - low_5y) * 100) if high_5y > low_5y else 50.0

            df_1y = df.tail(252)
            drop_6m = ((price - float(df_1y['High'].tail(126).max())) / float(df_1y['High'].tail(126).max())) * 100
            low_52, high_52 = float(df_1y['Low'].min()), float(df_1y['High'].max())
            pos_52w = ((price - low_52) / (high_52 - low_52) * 100) if high_52 > low_52 else 50.0
            ret_3m = ((price - float(df['Close'].iloc[-63])) / float(df['Close'].iloc[-63])) * 100
            rel_strength = round(ret_3m - dax_3m_ret, 1)

            f = fundamentals.get(ticker, {})
            upside = round(((f["target"] - price) / price) * 100, 1) if f.get("target") else None

            # --- V5.0 CONFIRMED UPTREND PULLBACK SCORING (MAX 100 PTS) ---
            score, reasons = 0, []

            # 1. Discounted Entry Zone (Max 25 pts — never enough on its own without trend reversal)
            if 32 <= rsi <= rsi_limit:
                score += 15
                reasons.append(f"Healthy Pullback RSI ({rsi:.1f})")
            elif rsi < 32:
                score += 10
                reasons.append(f"Deep Oversold RSI ({rsi:.1f})")
            elif rsi <= rsi_limit + 6:
                score += 8
                reasons.append(f"Cooled RSI ({rsi:.1f})")

            if -18.0 <= drop_6m <= -5.0:
                score += 10
                reasons.append(f"Moderate Dip ({drop_6m:.1f}% off 6M high)")

            # 2. Active Trend & Multi-Day Turnaround Confirmation (Max 50 pts)
            if above_200 and above_50 and above_20:
                score += 20
                reasons.append("Full Uptrend (>20d, >50d & >200d)")
            elif above_200 and above_20:
                score += 14
                reasons.append("Reclaimed 20d Trend (>200d)")
            elif above_50 and above_10:
                score += 12
                reasons.append("Above 50d & 10d Trend")

            if higher_low:
                score += 10
                reasons.append("Higher Low Formed")

            if rsi_rising_2d and above_10:
                score += 10
                reasons.append("2-Day Rising RSI (>10d SMA)")
            elif macd_bullish or (macd_improving and above_10):
                score += 8
                reasons.append("Bullish MACD Momentum")

            if sma20_rising:
                score += 5
                reasons.append("Rising 20d Slope")

            if rel_strength >= 2.0:
                score += 8
                reasons.append(f"Beats DAX (+{rel_strength}% 3M)")

            if vol_ratio >= 1.3 and above_10 and (price > float(prev['Close'])):
                score += 7
                reasons.append(f"High-Volume Up Day ({vol_ratio:.1f}x)")

            # 3. Fundamentals & Sentiment (Max 25 pts)
            if upside and upside >= 15:
                score += 10 if is_swing else 14
                reasons.append(f"Analyst Upside (+{upside}%)")
            elif upside and upside >= 5:
                score += 5

            if f.get("pe") and 0 < f["pe"] < 18:
                score += 6
                reasons.append(f"Reasonable P/E ({f['pe']})")

            if f.get("div", 0) >= 3.0:
                score += 4

            if f.get("mood_val", 0) > 0:
                score += 5
                reasons.append("Positive News")
            elif f.get("mood_val", 0) < 0:
                score = max(0, score - 10)
                reasons.append("Negative Headline Risk")

            # 4. Anti-Bleed & Falling-Knife Penalties
            if not above_50 and not above_200:
                score -= 25
                reasons.append("Downtrend Penalty (<50d & <200d)")
            if still_bleeding_1m:
                score -= 20
                reasons.append(f"1M Slide Unbroken ({ret_1m:+.1f}% 1M)")
            if pos_5y <= 15.0 and not above_50:
                score -= 15
                reasons.append("Near 5Y Low")

            score = max(0, min(score, 100))
            signal = "STRONG BUY WATCH" if score >= 65 else ("ACCUMULATE / WATCH" if score >= 45 else "WAIT / NEUTRAL")

            results.append({
                "Ticker": ticker, "Company": DAX40_TICKERS[ticker], "Price (€)": round(price, 2),
                "1M Chg (%)": round(ret_1m, 1), "6M Drop (%)": round(drop_6m, 1), "5Y Pos (%)": round(pos_5y, 0),
                "Rel Strength (%)": rel_strength, "RSI (14d)": round(rsi, 1),
                "Vol Ratio": round(vol_ratio, 2), "P/E": f["pe"] if f.get("pe") else np.nan, "Div (%)": f.get("div", 0.0),
                "Target Upside (%)": upside if upside is not None else np.nan, "Next Earnings": f.get("earn_str", "N/A"),
                "News Mood": f.get("mood_label", "Neutral ⚪"), "Score": score, "Signal": signal,
                "Key Drivers": ", ".join(reasons) if reasons else "Standard Range",
                "Earnings Risk": (f.get("days_to_earn") is not None and 0 <= f["days_to_earn"] <= 7),
                "Has Confirmed Uptrend": has_confirmed_uptrend,
                "Top Headline": f.get("top_headline")
            })
        except Exception:
            continue
    return pd.DataFrame(results).sort_values(by="Score", ascending=False)
st.title("🇩🇪 DAX 40 & European Blue-Chip Opportunity Scanner (v5.0)")
st.caption(f"Strategy: **{horizon}** • Strict Uptrend Reclaim Active • Updated: {datetime.now().strftime('%Y-%m-%d %H:%M CET')}")

macro = fetch_macro_context()
m1, m2, m3 = st.columns(3)
dax_m, eur_m, stoxx_m = macro["^GDAXI"], macro["EURUSD=X"], macro["^STOXX50E"]
if dax_m["price"]:
    m1.metric("DAX 40 Index", f"{dax_m['price']:,.0f} pts", f"{dax_m['chg']:+.2f}% • {'Bullish (>50d)' if dax_m['above_50d'] else 'Caution (<50d)'}")
if eur_m["price"]:
    m2.metric("EUR / USD", f"${eur_m['price']:.4f}", f"{eur_m['chg']:+.2f}%")
if stoxx_m["price"]:
    m3.metric("Euro Stoxx 50", f"{stoxx_m['price']:,.0f} pts", f"{stoxx_m['chg']:+.2f}%")

if require_macro_ok and dax_m["price"] and not dax_m["above_50d"]:
    st.warning("⚠️ **Regional Warning:** DAX 40 is below its 50-day moving average.")

st.divider()
with st.spinner("Scanning 5-year trends, 1-month momentum, and confirmed reversals..."):
    df_all = analyze_dax(rsi_threshold, "Swing" in horizon, dax_m.get("ret_3m", 0.0))

df_filtered = df_all.copy()
if require_uptrend_reclaim:
    df_filtered = df_filtered[df_filtered["Has Confirmed Uptrend"]]
if min_upside > -10:
    df_filtered = df_filtered[(df_filtered["Target Upside (%)"].isna()) | (df_filtered["Target Upside (%)"] >= min_upside)]
if max_pe > 0:
    df_filtered = df_filtered[(df_filtered["P/E"].isna()) | (df_filtered["P/E"] <= max_pe)]
if avoid_earnings:
    df_filtered = df_filtered[~df_filtered["Earnings Risk"]]

st.subheader("🏆 Top 3 Confirmed Rebound Candidates")
if df_filtered.empty:
    st.info("No stocks currently meet the Strict Reversal Filter. Try unchecking 'Strict Reversal Filter' in the sidebar or raising the RSI ceiling.")
else:
    top3 = df_filtered.head(3)
    cols = st.columns(len(top3))
    for idx, (_, row) in enumerate(top3.iterrows()):
        with cols[idx]:
            with st.container(border=True):
                st.markdown(f"### #{idx + 1} {row['Company']} (`{row['Ticker']}`)")
                st.metric(f"Score: {row['Score']}/100 • {row['Signal']}", f"€{row['Price (€)']:.2f}", f"1M: {row['1M Chg (%)']:+.1f}% • 6M: {row['6M Drop (%)']:.1f}% • RSI {row['RSI (14d)']}")
                st.caption(f"5Y Range: **{row['5Y Pos (%)']:.0f}%** | vs DAX (3M): **{row['Rel Strength (%)']:+.1f}%** | News: {row['News Mood']} | Earnings: **{row['Next Earnings']}**")
                st.markdown(build_candidate_paragraph(row, dax_m["above_50d"]))

st.divider()
st.subheader("📊 Full Market Ranking (Sorted by Confirmed Rebound Score)")
st.dataframe(df_filtered[["Ticker", "Company", "Price (€)", "1M Chg (%)", "6M Drop (%)", "5Y Pos (%)", "Rel Strength (%)", "RSI (14d)", "Vol Ratio", "P/E", "Div (%)", "Target Upside (%)", "Next Earnings", "Score", "Signal", "Key Drivers"]], use_container_width=True, hide_index=True)

st.divider()
st.subheader("🔍 Deep-Dive Charts & Recent News (Top 3 + Custom Lookup)")

def compute_atr(df, period=14):
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()

def render_deep_dive(ticker, suffix="top"):
    c1, c2 = st.columns([2, 1])
    raw_hist = yf.download(ticker, period="1y", interval="1d", progress=False)
    if isinstance(raw_hist.columns, pd.MultiIndex):
        raw_hist.columns = raw_hist.columns.get_level_values(0)
    hist = compute_indicators(raw_hist.dropna().copy())
    hist['ATR14'] = compute_atr(hist, 14)

    curr_price = float(hist['Close'].iloc[-1])
    atr_val = float(hist['ATR14'].iloc[-1]) if not np.isnan(hist['ATR14'].iloc[-1]) else curr_price * 0.02
    is_swing = "Swing" in horizon
    entry_low = round(curr_price - (0.5 * atr_val), 2)
    stop_mult = 1.5 if is_swing else 2.0
    tp_mult = 3.0 if is_swing else 4.0
    stop_loss = round(curr_price - (stop_mult * atr_val), 2)
    take_profit = round(curr_price + (tp_mult * atr_val), 2)
    risk_pct = round(((stop_loss - curr_price) / curr_price) * 100, 1)
    reward_pct = round(((take_profit - curr_price) / curr_price) * 100, 1)

    with c1:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=hist.index, open=hist['Open'], high=hist['High'], low=hist['Low'], close=hist['Close'], name="Price (€)"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['SMA20'], line=dict(color='cyan', dash='dot'), name="20-Day Reversal Line"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['SMA50'], line=dict(color='orange'), name="50-Day Trend"))
        fig.add_hline(y=take_profit, line_dash="dash", line_color="#00C853", annotation_text=f"Take Profit: €{take_profit:.2f}")
        fig.add_hline(y=stop_loss, line_dash="dash", line_color="#FF1744", annotation_text=f"Stop Loss: €{stop_loss:.2f}")
        fig.update_layout(title=f"{DAX40_TICKERS[ticker]} ({ticker}) — 1-Year Price, 20d/50d Trend & ATR Levels", xaxis_rangeslider_visible=False, height=480)
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{ticker}_{suffix}")

    with c2:
        row_data = df_all[df_all["Ticker"] == ticker].iloc[0]
        with st.container(border=True):
            st.markdown("**💰 Position Size Calculator**")
            in_col1, in_col2 = st.columns(2)
            local_budget = in_col1.number_input("Portfolio (€)", min_value=500, max_value=10000000, value=int(account_size), step=500, key=f"bud_{ticker}_{suffix}")
            local_risk = in_col2.number_input("Max Risk (%)", min_value=0.5, max_value=10.0, value=float(risk_per_trade_pct), step=0.5, key=f"rsk_{ticker}_{suffix}")
            risk_per_share = max(curr_price - stop_loss, 0.01)
            max_risk_eur = local_budget * (local_risk / 100.0)
            rec_shares = min(int(max_risk_eur // risk_per_share), int(local_budget // curr_price))
            position_cost = round(rec_shares * curr_price, 2)
            actual_risk_eur = round(rec_shares * risk_per_share, 2)
            potential_profit_eur = round(rec_shares * (take_profit - curr_price), 2)
            st.markdown(f"**Recommended Position ({local_risk}% Risk)**")
            st.write(f"- **Shares to Buy:** **{rec_shares} shares** (€{position_cost:,.2f} total)")
            st.write(f"- **Max Loss at Stop:** -€{actual_risk_eur:,.2f} (Budget cap: €{max_risk_eur:,.2f})")
            st.write(f"- **Target Gain at TP:** +€{potential_profit_eur:,.2f}")

        st.markdown(f"**🎯 ATR Trade Plan ({'Swing' if is_swing else 'Position'})**")
        st.write(f"- **14-Day ATR Volatility:** €{atr_val:.2f} / day")
        st.write(f"- **Entry Zone:** €{entry_low:.2f} – €{curr_price:.2f}")
        st.write(f"- **Stop-Loss ({stop_mult}x ATR):** €{stop_loss:.2f} ({risk_pct}%)")
        st.write(f"- **Take-Profit ({tp_mult}x ATR):** €{take_profit:.2f} (+{reward_pct}%)")
        st.divider()
        st.markdown(f"**Snapshot: {DAX40_TICKERS[ticker]}**")
        st.write(f"- **1-Month Change:** {row_data['1M Chg (%)']:+.1f}%")
        st.write(f"- **5Y Range Position:** {row_data['5Y Pos (%)']:.0f}% (0% = 5Y Low)")
        st.write(f"- **3M vs. DAX 40:** {row_data['Rel Strength (%)']:+.1f}%")
        st.write(f"- **Volume vs. 20D Avg:** {row_data['Vol Ratio']:.2f}x")
        st.write(f"- **P/E Ratio:** {row_data['P/E'] if not pd.isna(row_data['P/E']) else 'N/A'}")
        st.write(f"- **Dividend Yield:** {row_data['Div (%)']}%")
        st.write(f"- **Analyst Upside:** {row_data['Target Upside (%)'] if not pd.isna(row_data['Target Upside (%)']) else 'N/A'}%")
        st.write(f"- **Next Earnings:** {row_data['Next Earnings']}")
        st.divider()
        st.markdown(f"**Latest Headlines for {DAX40_TICKERS[ticker]}**")
        try:
            news_list = yf.Ticker(ticker).news or []
            if news_list:
                for item in news_list[:5]:
                    c = item.get("content") or item
                    title = c.get("title") or "Headline"
                    url_obj = c.get("canonicalUrl") or {}
                    link = url_obj.get("url") if isinstance(url_obj, dict) else (c.get("link") or "#")
                    st.markdown(f"- [{title}]({link})")
            else:
                st.info("No recent headlines found for this stock.")
        except Exception:
            st.info("News temporarily unavailable.")

top_candidates = df_filtered.head(3)["Ticker"].tolist() if not df_filtered.empty else df_all.head(3)["Ticker"].tolist()
tab_labels = [f"#{i+1} {DAX40_TICKERS[t]} ({t})" for i, t in enumerate(top_candidates)] + ["🔎 Inspect Any DAX Stock"]
tabs = st.tabs(tab_labels)

for i, ticker in enumerate(top_candidates):
    with tabs[i]:
        render_deep_dive(ticker, suffix=f"top_{i}")

with tabs[-1]:
    all_options = df_filtered["Ticker"].tolist() if not df_filtered.empty else df_all["Ticker"].tolist()
    custom_ticker = st.selectbox("Choose any company:", options=all_options, format_func=lambda x: f"{DAX40_TICKERS[x]} ({x})")
    if custom_ticker:
        render_deep_dive(custom_ticker, suffix="custom")


