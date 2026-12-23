import json
import os
import smtplib
from email.message import EmailMessage
import yfinance as yf
import pandas as pd

def send_email(subject, body):
    sender = os.environ.get("ALERT_EMAIL_SENDER")
    password = os.environ.get("ALERT_EMAIL_PASSWORD")
    receiver = os.environ.get("ALERT_EMAIL_RECEIVER")
    if not sender or not password or not receiver:
        print("Missing email secrets.")
        return
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = receiver
    msg.set_content(body)
    with smtplib.SMTP_SSL("smtp." + "gmail.com", 465) as smtp:
        smtp.login(sender, password)
        smtp.send_message(msg)
    print(f"Sent alert: {subject}")

def check_trades():
    if not os.path.exists("trades.json"):
        return
    with open("trades.json", "r") as f:
        trades = json.load(f)
    if not trades:
        print("No active trades to monitor.")
        return

    for trade in trades:
        tk = trade["ticker"]
        name = trade.get("name", tk)
        buy_px = float(trade["buy_price"])
        invested = float(trade["invested"])
        target_profit = float(trade.get("target_profit", 500))

        df = yf.download(tk, period="1mo", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 15:
            continue

        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs()
        ], axis=1).max(axis=1)
        atr = float(tr.rolling(14).mean().iloc[-1])

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + (gain / loss)))).iloc[-1])

        intraday = yf.download(tk, period="2d", interval="15m", progress=False)
        if isinstance(intraday.columns, pd.MultiIndex):
            intraday.columns = intraday.columns.get_level_values(0)
        curr_px = float(intraday["Close"].dropna().iloc[-1]) if not intraday.empty else float(df["Close"].iloc[-1])

        shares = invested / buy_px
        pnl_eur = (shares * curr_px) - invested
        pnl_pct = (pnl_eur / invested) * 100
        stop_px = buy_px - (1.2 * atr)
        tp_px = buy_px + (1.5 * atr)

        alert_reason = None
        if pnl_eur >= target_profit:
            alert_reason = f"PROFIT TARGET REACHED (+€{pnl_eur:,.2f} >= €{target_profit:,.0f})"
        elif curr_px >= tp_px or rsi >= 70:
            alert_reason = f"ATR TAKE-PROFIT / OVERBOUGHT RSI ({rsi:.1f})"
        elif curr_px <= stop_px:
            alert_reason = f"STOP-LOSS HIT (Price €{curr_px:.2f} <= €{stop_px:.2f})"

        if alert_reason:
            subject = f"🚨 SELL ALERT: {name} ({tk}) | P&L: €{pnl_eur:+,.2f}"
            body = (
                f"24/7 Xetra Position Monitor Alert\n\n"
                f"Stock: {name} ({tk})\n"
                f"Trigger: {alert_reason}\n"
                f"Buy Price: €{buy_px:.2f} (Invested: €{invested:,.2f})\n"
                f"Current Price: €{curr_px:.2f}\n"
                f"Unrealized P&L: €{pnl_eur:+,.2f} ({pnl_pct:+.2f}%)\n"
                f"Stop-Loss: €{stop_px:.2f} | Take-Profit: €{tp_px:.2f}\n\n"
                f"Open your Streamlit dashboard and click 'Sold' once executed."
            )
            send_email(subject, body)
        else:
            print(f"{tk}: €{curr_px:.2f} | P&L €{pnl_eur:+.2f} (Holding)")

if __name__ == "__main__":
    check_trades()
