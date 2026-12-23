import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timezone
import json
import base64
import requests

st.set_page_config(page_title="DAX 40 Intraday & Swing Profit Scanner v6.0", layout="wide")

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

PROVEN_MOVERS = {"SIE.DE", "BAS.DE", "ADS.DE", "MTX.DE", "MRK.DE"}

st.sidebar.header("🎯 Daily Profit & Liquidity Goals")
target_daily_profit = st.sidebar.slider("Target Daily Profit (€)", min_value=250, max_value=1000, value=500, step=50)
max_deploy_capital = st.sidebar.number_input("Max Capital per Trade (€)", min_value=5000, max_value=500000, value=35000, step=2500, help="Filters/penalizes slow stocks that require more than this budget to generate your daily profit target.")
min_daily_atr_pct = st.sidebar.slider("Min. Daily Swing Range (ATR %)", min_value=1.0, max_value=3.5, value=1.8, step=0.1, help="Ensures the stock moves enough each day to hit €250–€1,000.")
min_turnover_m = st.sidebar.slider("Min. Daily Liquidity (€ Millions)", min_value=10, max_value=200, value=40, step=10, help="Ensures tight Xetra spreads and instant order fills.")

st.sidebar.divider()
st.sidebar.header("⚙️ Trend & Reversal Filters")
horizon = st.sidebar.radio("Holding Horizon", ["Intraday / Short Swing (1–5 Days)", "Position Hold (1–6 Months)"])
default_rsi = 45 if "Intraday" in horizon else 46
rsi_threshold = st.sidebar.slider("Pullback RSI Ceiling (<)", 25, 65, default_rsi)
avoid_earnings = st.sidebar.checkbox("Exclude Stocks Reporting Earnings in < 7 Days", value=True)
require_uptrend_reclaim = st.sidebar.checkbox("Strict Reversal Filter (Require Active Bounce)", value=True)
require_macro_ok = st.sidebar.checkbox("Warn if DAX Index is below 50-Day Trend", value=True)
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
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['ATR14'] = tr.rolling(window=14).mean()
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

def build_candidate_paragraph(row, dax_bullish, goal_eur):
    proven_tag = " **[⭐ Proven Mover]**" if row["Proven Mover"] else ""
    tech = (
        f"**{row['Company']} ({row['Ticker']})**{proven_tag} is trading at **€{row['Price (€)']:.2f}** with a "
        f"**{row['Daily ATR (%)']:.2f}% average daily range (€{row['Daily ATR (€)']:.2f}/share)** and **€{row['Liquidity (€M)']:.0f}M** daily Xetra turnover."
    )
    profit_math = (
        f"Capturing a realistic 75% intraday swing (€{row['Daily ATR (€)'] * 0.75:.2f}/share) requires **{row['Shares for Target']} shares "
        f"(€{row['Capital Needed (€)']:,.0f})** to reach your **€{goal_eur} daily profit goal**, supported by **{row['Key Drivers'].lower()}**."
    )
    macro_note = "Regional DAX momentum is supportive" if dax_bullish else "DAX 40 is below its 50-day trend, so use tight intraday stops"
    head = f"; check latest headline (*\"{row['Top Headline']}\"*) before entering." if row["Top Headline"] else "; verify news below before entering."
    return f"{tech} {profit_math} {macro_note}{head}"

@st.cache_data(ttl=900)
def analyze_dax(rsi_limit, is_intraday, dax_3m_ret, goal_eur, cap_limit):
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

            # Liquidity & Daily Volatility Math
            atr_eur = float(latest['ATR14']) if not np.isnan(latest['ATR14']) else price * 0.02
            atr_pct = (atr_eur / price) * 100
            avg_vol_20d = float(df['Volume'].tail(20).mean())
            turnover_eur_m = (avg_vol_20d * price) / 1_000_000.0

            # Capital Needed to Earn Target Daily Profit on a 0.75x ATR Intraday Swing
            realistic_move_eur = max(atr_eur * 0.75, 0.05)
            shares_for_goal = int(np.ceil(goal_eur / realistic_move_eur))
            capital_needed = round(shares_for_goal * price, 0)

            # Trend & Reversal Checks
            above_10, above_20 = price > sma10, price > sma20
            above_50, above_200 = price > sma50, price > sma200
            sma20_rising = sma20 > prev_sma20
            rsi_rising_2d = (rsi > prev_rsi) and (prev_rsi >= prev2_rsi)
            macd_bullish = float(latest['MACD']) > float(latest['Signal_Line'])
            macd_improving = float(latest['MACD'] - latest['Signal_Line']) > float(prev['MACD'] - prev['Signal_Line'])

            low_recent_5d = float(df['Low'].tail(5).min())
            low_prior_15d = float(df['Low'].iloc[-20:-5].min())
            higher_low = low_recent_5d > low_prior_15d

            ret_1m = ((price - float(df['Close'].iloc[-21])) / float(df['Close'].iloc[-21])) * 100
            still_bleeding_1m = (ret_1m < -2.0) and (not above_20)
            has_confirmed_uptrend = (above_20 and (rsi > prev_rsi or macd_improving)) or (above_50 and above_10)

            low_5y, high_5y = float(df['Low'].min()), float(df['High'].max())
            pos_5y = ((price - low_5y) / (high_5y - low_5y) * 100) if high_5y > low_5y else 50.0
            df_1y = df.tail(252)
            drop_6m = ((price - float(df_1y['High'].tail(126).max())) / float(df_1y['High'].tail(126).max())) * 100
            ret_3m = ((price - float(df['Close'].iloc[-63])) / float(df['Close'].iloc[-63])) * 100
            rel_strength = round(ret_3m - dax_3m_ret, 1)

            f = fundamentals.get(ticker, {})
            upside = round(((f["target"] - price) / price) * 100, 1) if f.get("target") else None
            is_proven = ticker in PROVEN_MOVERS

            # --- V6.0 DAILY PROFIT + LIQUIDITY + REVERSAL SCORING (MAX 100 PTS) ---
            score, reasons = 0, []

            # 1. Intraday Volatility & Liquidity Fit (Max 35 pts)
            if atr_pct >= 2.2:
                score += 18
                reasons.append(f"High Daily Swing ({atr_pct:.1f}% ATR)")
            elif atr_pct >= 1.7:
                score += 12
                reasons.append(f"Good Daily Swing ({atr_pct:.1f}% ATR)")
            else:
                score -= 10
                reasons.append(f"Low Daily Volatility ({atr_pct:.1f}% ATR)")

            if turnover_eur_m >= 80:
                score += 12
                reasons.append(f"Deep Liquidity (€{turnover_eur_m:.0f}M/day)")
            elif turnover_eur_m >= 40:
                score += 7
                reasons.append(f"Solid Liquidity (€{turnover_eur_m:.0f}M/day)")

            if is_proven:
                score += 5
                reasons.append("Proven Intraday Mover")

            # 2. Active Trend & Multi-Day Turnaround Confirmation (Max 45 pts)
            if above_200 and above_50 and above_20:
                score += 16
                reasons.append("Full Uptrend (>20d, >50d & >200d)")
            elif above_200 and above_20:
                score += 11
                reasons.append("Reclaimed 20d Trend (>200d)")
            elif above_50 and above_10:
                score += 10
                reasons.append("Above 50d & 10d Trend")

            if 32 <= rsi <= rsi_limit:
                score += 12
                reasons.append(f"Pullback Entry RSI ({rsi:.1f})")
            elif rsi <= rsi_limit + 6:
                score += 6

            if higher_low:
                score += 8
                reasons.append("Higher Low Formed")

            if rsi_rising_2d and above_10:
                score += 9
                reasons.append("2-Day Rising RSI")
            elif macd_bullish or (macd_improving and above_10):
                score += 7
                reasons.append("Bullish MACD Momentum")

            # 3. Fundamentals & Sentiment (Max 20 pts)
            if upside and upside >= 12:
                score += 8
                reasons.append(f"Analyst Upside (+{upside}%)")
            if f.get("pe") and 0 < f["pe"] < 20:
                score += 5
            if vol_ratio >= 1.25 and above_10 and (price > float(prev['Close'])):
                score += 4
                reasons.append(f"Volume Surge ({vol_ratio:.1f}x)")
            if f.get("mood_val", 0) > 0:
                score += 3
                reasons.append("Positive News")
            elif f.get("mood_val", 0) < 0:
                score = max(0, score - 10)
                reasons.append("Negative Headline Risk")

            # 4. Capital Efficiency & Anti-Bleed Penalties
            if capital_needed > cap_limit:
                score -= 15
                reasons.append(f"Requires €{capital_needed:,.0f} (>Budget)")
            if not above_50 and not above_200:
                score -= 25
                reasons.append("Downtrend Penalty (<50d & <200d)")
            if still_bleeding_1m:
                score -= 20
                reasons.append(f"1M Slide Unbroken ({ret_1m:+.1f}% 1M)")

            score = max(0, min(score, 100))
            signal = "STRONG BUY WATCH" if score >= 65 else ("ACCUMULATE / WATCH" if score >= 45 else "WAIT / NEUTRAL")

            results.append({
                "Ticker": ticker, "Company": DAX40_TICKERS[ticker], "Price (€)": round(price, 2),
                "Daily ATR (€)": round(atr_eur, 2), "Daily ATR (%)": round(atr_pct, 2),
                "Liquidity (€M)": round(turnover_eur_m, 0), "Shares for Target": shares_for_goal,
                "Capital Needed (€)": capital_needed, "1M Chg (%)": round(ret_1m, 1),
                "6M Drop (%)": round(drop_6m, 1), "5Y Pos (%)": round(pos_5y, 0),
                "Rel Strength (%)": rel_strength, "RSI (14d)": round(rsi, 1),
                "Vol Ratio": round(vol_ratio, 2), "P/E": f["pe"] if f.get("pe") else np.nan,
                "Div (%)": f.get("div", 0.0), "Target Upside (%)": upside if upside is not None else np.nan,
                "Next Earnings": f.get("earn_str", "N/A"), "News Mood": f.get("mood_label", "Neutral ⚪"),
                "Score": score, "Signal": signal,
                "Key Drivers": ", ".join(reasons) if reasons else "Standard Range",
                "Earnings Risk": (f.get("days_to_earn") is not None and 0 <= f["days_to_earn"] <= 7),
                "Has Confirmed Uptrend": has_confirmed_uptrend,
                "Proven Mover": is_proven,
                "Top Headline": f.get("top_headline")
            })
        except Exception:
            continue
    return pd.DataFrame(results).sort_values(by="Score", ascending=False)

st.title("🇩🇪 DAX 40 Intraday & Swing Profit Scanner (v6.0)")
st.caption(f"Daily Target: **€{target_daily_profit}/day** • Max Capital: **€{max_deploy_capital:,.0f}** • Min Swing: **{min_daily_atr_pct}% ATR** • Updated: {datetime.now().strftime('%Y-%m-%d %H:%M CET')}")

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
with st.spinner("Calculating daily ATR swings, Xetra liquidity, and capital required for your target..."):
    df_all = analyze_dax(rsi_threshold, "Intraday" in horizon, dax_m.get("ret_3m", 0.0), target_daily_profit, max_deploy_capital)

df_filtered = df_all.copy()
df_filtered = df_filtered[(df_filtered["Daily ATR (%)"] >= min_daily_atr_pct) & (df_filtered["Liquidity (€M)"] >= min_turnover_m)]
if require_uptrend_reclaim:
    df_filtered = df_filtered[df_filtered["Has Confirmed Uptrend"]]
if avoid_earnings:
    df_filtered = df_filtered[~df_filtered["Earnings Risk"]]

def get_github_trades_url(repo):
    return "https://api." + "github.com" + "/" + "repos" + "/" + repo.strip("/") + "/contents/trades.json"

def load_trades_from_github():
    token = st.secrets.get("GITHUB_TOKEN")
    repo = st.secrets.get("GITHUB_REPO")
    if not token or not repo:
        return st.session_state.get("active_trades", []), None
    url = get_github_trades_url(repo)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            data = r.json()
            content = base64.b64decode(data["content"]).decode("utf-8")
            return json.loads(content), data["sha"]
        st.session_state["last_sync_status"] = f"⚠️ GitHub Read Error ({r.status_code}): Check GITHUB_REPO & GITHUB_TOKEN in Secrets."
    except Exception as e:
        st.session_state["last_sync_status"] = f"⚠️ Connection Error: {e}"
    return st.session_state.get("active_trades", []), None

def save_trades_to_github(trades_list, sha=None):
    st.session_state["active_trades"] = trades_list
    token = st.secrets.get("GITHUB_TOKEN")
    repo = st.secrets.get("GITHUB_REPO")
    if not token or not repo:
        st.session_state["last_sync_status"] = "⚠️ Missing GITHUB_TOKEN or GITHUB_REPO in Streamlit Secrets."
        return False
    url = get_github_trades_url(repo)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    if not sha:
        _, sha = load_trades_from_github()
    encoded = base64.b64encode(json.dumps(trades_list, indent=2).encode("utf-8")).decode("utf-8")
    payload = {"message": "Update active trades from dashboard", "content": encoded}
    if sha:
        payload["sha"] = sha
    try:
        r = requests.put(url, headers=headers, json=payload, timeout=10)
        if r.status_code in (200, 201):
            st.session_state["last_sync_status"] = "✅ Synced to 24/7 background monitor!"
            return True
        st.session_state["last_sync_status"] = f"❌ GitHub Save Failed ({r.status_code}): {r.json().get('message', '')}"
        return False
    except Exception as e:
        st.session_state["last_sync_status"] = f"❌ Sync Error: {e}"
        return False


st.subheader("💼 Active Trade & 24/7 Exit Signal Monitor")
if "last_sync_status" in st.session_state:
    st.caption(st.session_state["last_sync_status"])

trades_data, current_sha = load_trades_from_github()
st.session_state["active_trades"] = trades_data

with st.expander("➕ Enter a New Stock Purchase", expanded=len(trades_data) == 0):
    t_col1, t_col2, t_col3, t_col4, t_col5 = st.columns([2, 1.3, 1.5, 1.3, 1.1])
    bought_ticker = t_col1.selectbox(
        "Stock Bought",
        options=list(DAX40_TICKERS.keys()),
        format_func=lambda x: f"{DAX40_TICKERS[x]} ({x})",
        key="buy_ticker_input"
    )
    default_px = float(df_all[df_all["Ticker"] == bought_ticker]["Price (€)"].iloc[0]) if not df_all[df_all["Ticker"] == bought_ticker].empty else 100.0
    buy_price = t_col2.number_input("Buy Price (€)", min_value=0.1, value=default_px, step=0.1, key="buy_px_input")
    invested_eur = t_col3.number_input("Amount Invested (€)", min_value=100.0, value=25000.0, step=500.0, key="buy_amt_input")
    buy_date = t_col4.date_input("Date Bought", value=datetime.now().date(), key="buy_date_input")
    t_col5.markdown("<br>", unsafe_allow_html=True)
    if t_col5.button("Track Trade", type="primary"):
        new_trade = {
            "id": f"{bought_ticker}_{int(datetime.now().timestamp())}",
            "ticker": bought_ticker,
            "name": DAX40_TICKERS[bought_ticker],
            "buy_price": round(float(buy_price), 2),
            "invested": round(float(invested_eur), 2),
            "target_profit": int(target_daily_profit),
            "date": str(buy_date)
        }
        updated_list = trades_data + [new_trade]
        ok, sync_msg = save_trades_to_github(updated_list, current_sha)
        if ok:
            st.success(sync_msg)
        else:
            st.warning(sync_msg)
        st.rerun()

if trades_data:
    for idx, trade in enumerate(trades_data):
        tk = trade["ticker"]
        row_match = df_all[df_all["Ticker"] == tk]
        atr_val = float(row_match["Daily ATR (€)"].iloc[0]) if not row_match.empty else trade["buy_price"] * 0.02
        rsi_val = float(row_match["RSI (14d)"].iloc[0]) if not row_match.empty else 50.0
        curr_px = float(row_match["Price (€)"].iloc[0]) if not row_match.empty else trade["buy_price"]

        shares_held = trade["invested"] / trade["buy_price"]
        pnl_eur = (shares_held * curr_px) - trade["invested"]
        pnl_pct = (pnl_eur / trade["invested"]) * 100
        goal_eur = trade.get("target_profit", target_daily_profit)
        stop_px = trade["buy_price"] - (1.2 * atr_val)
        tp_px = trade["buy_price"] + (1.5 * atr_val)

        if pnl_eur >= goal_eur:
            action = f"💰 SELL NOW — Hit +€{pnl_eur:,.2f} (Target: €{goal_eur})"
            box_fn = st.success
        elif curr_px >= tp_px or rsi_val >= 70:
            action = f"🔔 TAKE PROFIT — ATR Target / Overbought RSI ({rsi_val:.1f})"
            box_fn = st.success
        elif curr_px <= stop_px:
            action = f"🛑 EXIT / STOP-LOSS — Price dropped below €{stop_px:.2f}"
            box_fn = st.error
        elif pnl_eur > 0:
            action = f"📈 HOLD / IN PROFIT (+€{pnl_eur:,.2f}) — Target Exit: €{tp_px:.2f}"
            box_fn = st.info
        else:
            action = f"⏳ HOLD — Waiting for Rebound (Stop: €{stop_px:.2f} | Target: €{tp_px:.2f})"
            box_fn = st.warning

        with st.container(border=True):
            p1, p2, p3, p4 = st.columns([2, 1.5, 2.5, 0.8])
            p1.markdown(f"**{DAX40_TICKERS.get(tk, tk)} (`{tk}`)**\nBought: {trade['date']} @ **€{trade['buy_price']:.2f}** (€{trade['invested']:,.0f})")
            p2.metric("Live P&L", f"€{pnl_eur:+,.2f}", f"{pnl_pct:+.2f}% (Now €{curr_px:.2f})")
            with p3:
                box_fn(action)
            if p4.button("✖ Sold", key=f"del_trade_{idx}"):
                remaining = [t for i, t in enumerate(trades_data) if i != idx]
                save_trades_to_github(remaining, current_sha)
                st.rerun()

st.divider()

st.subheader(f"🏆 Top 3 Liquid Movers to Hit €{target_daily_profit}/Day")
if df_filtered.empty:
    st.info("No stocks currently meet all volatility, liquidity, and reversal filters. Try lowering 'Min. Daily Swing Range (ATR %)' or unchecking 'Strict Reversal Filter' in the sidebar.")
else:
    top3 = df_filtered.head(3)
    cols = st.columns(len(top3))
    for idx, (_, row) in enumerate(top3.iterrows()):
        with cols[idx]:
            with st.container(border=True):
                star = " ⭐" if row["Proven Mover"] else ""
                st.markdown(f"### #{idx + 1} {row['Company']} (`{row['Ticker']}`){star}")
                st.metric(
                    f"Score: {row['Score']}/100 • {row['Signal']}",
                    f"€{row['Price (€)']:.2f}",
                    f"ATR: €{row['Daily ATR (€)']:.2f} ({row['Daily ATR (%)']:.2f}%/day) • Liq: €{row['Liquidity (€M)']:.0f}M"
                )
                st.caption(f"For **€{target_daily_profit}/day**: Buy **{row['Shares for Target']} shares** (**€{row['Capital Needed (€)']:,.0f}**) | 1M: **{row['1M Chg (%)']:+.1f}%**")
                st.markdown(build_candidate_paragraph(row, dax_m["above_50d"], target_daily_profit))

st.divider()
st.subheader("📊 Full DAX 40 Liquidity, Daily Swing & Profit-Target Ranking")
st.dataframe(
    df_filtered[[
        "Ticker", "Company", "Price (€)", "Daily ATR (€)", "Daily ATR (%)", "Liquidity (€M)",
        "Shares for Target", "Capital Needed (€)", "1M Chg (%)", "RSI (14d)", "Next Earnings",
        "Score", "Signal", "Key Drivers"
    ]],
    use_container_width=True,
    hide_index=True
)

st.divider()
st.subheader("🔍 Deep-Dive Charts & Target-Profit Calculator (Top 3 + Custom Lookup)")

def render_deep_dive(ticker, suffix="top"):
    c1, c2 = st.columns([2, 1])
    raw_hist = yf.download(ticker, period="1y", interval="1d", progress=False)
    if isinstance(raw_hist.columns, pd.MultiIndex):
        raw_hist.columns = raw_hist.columns.get_level_values(0)
    hist = compute_indicators(raw_hist.dropna().copy())

    curr_price = float(hist['Close'].iloc[-1])
    atr_val = float(hist['ATR14'].iloc[-1]) if not np.isnan(hist['ATR14'].iloc[-1]) else curr_price * 0.02
    is_intraday = "Intraday" in horizon
    entry_low = round(curr_price - (0.35 * atr_val), 2)
    stop_mult = 1.2 if is_intraday else 2.0
    tp_mult = 1.5 if is_intraday else 3.5
    stop_loss = round(curr_price - (stop_mult * atr_val), 2)
    take_profit = round(curr_price + (tp_mult * atr_val), 2)
    risk_pct = round(((stop_loss - curr_price) / curr_price) * 100, 1)
    reward_pct = round(((take_profit - curr_price) / curr_price) * 100, 1)

    with c1:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=hist.index, open=hist['Open'], high=hist['High'], low=hist['Low'], close=hist['Close'], name="Price (€)"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['SMA20'], line=dict(color='cyan', dash='dot'), name="20-Day Reversal Line"))
        fig.add_trace(go.Scatter(x=hist.index, y=hist['SMA50'], line=dict(color='orange'), name="50-Day Trend"))
        fig.add_hline(y=take_profit, line_dash="dash", line_color="#00C853", annotation_text=f"Target Exit: €{take_profit:.2f}")
        fig.add_hline(y=stop_loss, line_dash="dash", line_color="#FF1744", annotation_text=f"Stop Loss: €{stop_loss:.2f}")
        fig.update_layout(title=f"{DAX40_TICKERS[ticker]} ({ticker}) — 1-Year Price, 20d/50d Trend & ATR Levels", xaxis_rangeslider_visible=False, height=480)
        st.plotly_chart(fig, use_container_width=True, key=f"chart_{ticker}_{suffix}")

    with c2:
        row_data = df_all[df_all["Ticker"] == ticker].iloc[0]
        with st.container(border=True):
            st.markdown("**💰 Daily Profit Target Calculator**")
            in_col1, in_col2 = st.columns(2)
            local_goal = in_col1.number_input("Target Profit (€)", min_value=100, max_value=5000, value=int(target_daily_profit), step=50, key=f"goal_{ticker}_{suffix}")
            local_swing_capture = in_col2.selectbox("Expected Swing", ["75% of Daily ATR (Realistic)", "100% of Daily ATR (Full Day)"], key=f"swg_{ticker}_{suffix}")

            capture_mult = 0.75 if "75%" in local_swing_capture else 1.0
            expected_gain_per_share = max(atr_val * capture_mult, 0.05)
            shares_needed = int(np.ceil(local_goal / expected_gain_per_share))
            capital_req = round(shares_needed * curr_price, 2)
            risk_per_share = max(curr_price - stop_loss, 0.01)
            stop_risk_eur = round(shares_needed * risk_per_share, 2)

            st.markdown(f"**Order Plan to Earn €{local_goal:,}/Day**")
            st.write(f"- **Shares to Buy:** **{shares_needed} shares** (€{capital_req:,.2f} capital)")
            st.write(f"- **Expected Gain ({int(capture_mult*100)}% ATR):** +€{shares_needed * expected_gain_per_share:,.2f}")
            st.write(f"- **Risk if Stop Hit ({stop_mult}x ATR):** -€{stop_risk_eur:,.2f}")

        st.markdown(f"**🎯 Intraday / Swing Levels**")
        st.write(f"- **Daily Volatility (ATR14):** €{atr_val:.2f} ({row_data['Daily ATR (%)']:.2f}%/day)")
        st.write(f"- **Daily Xetra Liquidity:** €{row_data['Liquidity (€M)']:.0f}M / day")
        st.write(f"- **Dip Entry Zone:** €{entry_low:.2f} – €{curr_price:.2f}")
        st.write(f"- **Stop-Loss ({stop_mult}x ATR):** €{stop_loss:.2f} ({risk_pct}%)")
        st.write(f"- **Target Exit ({tp_mult}x ATR):** €{take_profit:.2f} (+{reward_pct}%)")
        st.divider()
        st.markdown(f"**Snapshot: {DAX40_TICKERS[ticker]}**")
        st.write(f"- **1-Month Change:** {row_data['1M Chg (%)']:+.1f}%")
        st.write(f"- **P/E Ratio:** {row_data['P/E'] if not pd.isna(row_data['P/E']) else 'N/A'}")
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



