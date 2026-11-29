#!/usr/bin/env python3
"""
SIGNAL BOT - EMA trend + ATR stop-loss/take-profit signals sent to Telegram.

This script NEVER connects to a broker or trading account. It only reads free
public price data and sends you a message. You place every trade yourself.

Usage:
    python signal_bot.py                  # check once (what GitHub Actions runs)
    python signal_bot.py --loop           # keep running on your PC, check every candle
    python signal_bot.py --backtest       # replay the strategy on recent data
    python signal_bot.py --test-telegram  # send a test message to your phone
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# ============================== SETTINGS ====================================
SYMBOLS = [
    # (Yahoo Finance ticker, name shown in alerts, price decimals)
    ("EURUSD=X", "EURUSD", 5),
    ("GBPUSD=X", "GBPUSD", 5),
    ("USDJPY=X", "USDJPY", 3),
    ("AAPL", "AAPL", 2),
    ("MSFT", "MSFT", 2),
    ("NVDA", "NVDA", 2),
]

INTERVAL = "15m"      # keep at 15m or higher (avoid trades shorter than 5 minutes)
PERIOD = "30d"        # how much history to download (15m data is limited to 60d)

FAST, SLOW, TREND = 20, 50, 200   # EMA lengths
USE_TREND_FILTER = True           # only BUY above the 200 EMA, only SELL below it
ATR_LEN = 14
SL_MULT = 1.5                     # stop-loss = 1.5 x ATR away from entry
RR = 2.0                          # take-profit = 2 x the stop distance
ALLOW_LONG = True
ALLOW_SHORT = True

ACCOUNT_SIZE = 0      # optional: your account size in $ (0 = don't show risk amount)
RISK_PCT = 0.5        # optional: % of account you risk per trade
# ============================================================================

STATE_FILE = Path(__file__).with_name("state.json")
INTERVAL_MIN = int(INTERVAL[:-1]) * (60 if INTERVAL.endswith("h") else 1)


# ------------------------------- Data ---------------------------------------
def fetch(ticker: str) -> pd.DataFrame:
    """Download candles and drop the candle that is still forming."""
    df = yf.Ticker(ticker).history(interval=INTERVAL, period=PERIOD, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError("no data returned")
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.columns = ["open", "high", "low", "close"]
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    df.index = idx.tz_convert("UTC")
    candle_end = df.index + pd.Timedelta(minutes=INTERVAL_MIN)
    df = df[candle_end <= pd.Timestamp.now(tz="UTC")]
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    df["fast"] = c.ewm(span=FAST, adjust=False).mean()
    df["slow"] = c.ewm(span=SLOW, adjust=False).mean()
    df["trend"] = c.ewm(span=TREND, adjust=False).mean()
    prev = c.shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / ATR_LEN, adjust=False).mean()
    df["cross_up"] = (df["fast"] > df["slow"]) & (df["fast"].shift(1) <= df["slow"].shift(1))
    df["cross_dn"] = (df["fast"] < df["slow"]) & (df["fast"].shift(1) >= df["slow"].shift(1))
    return df


# ------------------------------ Strategy ------------------------------------
def run_bars(df, start, pos, name, digits):
    """Replay candles from position `start`. Returns (events, open_position)."""
    f = lambda x: f"{x:.{digits}f}"
    events = []
    for i in range(max(start, TREND), len(df)):
        bar = df.iloc[i]
        ts = df.index[i]
        when = ts.strftime("%Y-%m-%d %H:%M") + " UTC"

        if pos is not None:
            buy = pos["side"] == "BUY"
            hit_sl = bar["low"] <= pos["sl"] if buy else bar["high"] >= pos["sl"]
            hit_tp = bar["high"] >= pos["tp"] if buy else bar["low"] <= pos["tp"]
            if hit_sl or hit_tp:      # if both in one candle, assume the worst (stop first)
                r = -1.0 if hit_sl else RR
                level = pos["sl"] if hit_sl else pos["tp"]
                label = "STOP-LOSS" if hit_sl else "TAKE-PROFIT"
                events.append({"ts": ts, "r": r, "text":
                    f"{'❌' if hit_sl else '✅'} {name}: {label} level {f(level)} was reached "
                    f"({when}).\nIf you took this {pos['side']}, check that it has closed."})
                pos = None
                continue
            opposite = bar["cross_dn"] if buy else bar["cross_up"]
            if opposite:
                risk = abs(pos["entry"] - pos["sl"])
                move = bar["close"] - pos["entry"] if buy else pos["entry"] - bar["close"]
                events.append({"ts": ts, "r": float(move / risk), "text":
                    f"⚪ {name}: opposite signal ({when}).\n"
                    f"If you are in the {pos['side']}, consider closing near {f(bar['close'])}."})
                pos = None
            continue

        side = None
        if ALLOW_LONG and bar["cross_up"] and (not USE_TREND_FILTER or bar["close"] > bar["trend"]):
            side = "BUY"
        elif ALLOW_SHORT and bar["cross_dn"] and (not USE_TREND_FILTER or bar["close"] < bar["trend"]):
            side = "SELL"
        if side:
            entry = float(bar["close"])
            dist = float(bar["atr"]) * SL_MULT
            sl = entry - dist if side == "BUY" else entry + dist
            tp = entry + dist * RR if side == "BUY" else entry - dist * RR
            pos = {"side": side, "entry": entry, "sl": sl, "tp": tp, "opened": ts.isoformat()}
            risk_line = ""
            if ACCOUNT_SIZE > 0:
                risk_line = (f"\nRisk {RISK_PCT}% of account = ${ACCOUNT_SIZE * RISK_PCT / 100:.2f}. "
                             f"Size the trade so a loss at the stop costs about that.")
            events.append({"ts": ts, "r": None, "text":
                f"{'🟢' if side == 'BUY' else '🔴'} {side} {name} ({INTERVAL})\n"
                f"Entry ≈ {f(entry)}\n"
                f"Stop-loss: {f(sl)}  ({f(dist)} away)\n"
                f"Take-profit: {f(tp)}\n"
                f"Candle closed: {when}{risk_line}\n"
                f"Check the live price first. Skip it if price has already moved far from the entry."})
    return events, pos


# ------------------------------ Telegram ------------------------------------
def send(text: str):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[Telegram not configured - printing instead]\n" + text + "\n")
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=20)
    if not r.ok:
        print("Telegram error:", r.status_code, r.text)


# ------------------------------- State --------------------------------------
def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except json.JSONDecodeError:
            pass
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2))


# ------------------------------- Modes --------------------------------------
def run_once():
    state = load_state()
    started = []
    for ticker, name, digits in SYMBOLS:
        try:
            df = add_indicators(fetch(ticker))
            entry = state.get(name)
            if entry is None:       # first run: start from now, don't replay history
                state[name] = {"last_ts": df.index[-1].isoformat(), "pos": None}
                started.append(name)
                print(f"{name}: started watching")
                continue
            start = df.index.searchsorted(pd.Timestamp(entry["last_ts"]), side="right")
            events, pos = run_bars(df, start, entry["pos"], name, digits)
            for ev in events:
                send(ev["text"])
            state[name] = {"last_ts": df.index[-1].isoformat(), "pos": pos}
            print(f"{name}: checked, {len(events)} new alert(s)")
        except Exception as exc:
            print(f"{name}: ERROR - {exc}")
    save_state(state)
    if started:
        send("✅ Signal bot is running.\nWatching: " + ", ".join(started) +
             f" on the {INTERVAL} chart.\nYou will get a message when a signal appears.")


def backtest():
    print(f"Backtest on the last {PERIOD} of {INTERVAL} candles. R = multiples of the amount risked per trade.\n")
    for ticker, name, digits in SYMBOLS:
        try:
            df = add_indicators(fetch(ticker))
        except Exception as exc:
            print(f"{name}: ERROR - {exc}")
            continue
        events, _ = run_bars(df, 0, None, name, digits)
        rs = [e["r"] for e in events if e["r"] is not None]
        if not rs:
            print(f"{name}: no completed trades in this period")
            continue
        wins = sum(1 for r in rs if r > 0)
        equity, peak, max_dd = 0.0, 0.0, 0.0
        for r in rs:
            equity += r
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)
        print(f"{name}: {len(rs)} trades | win rate {wins / len(rs):.0%} | "
              f"total {sum(rs):+.1f}R | avg {sum(rs) / len(rs):+.2f}R | worst drawdown {max_dd:.1f}R")
    print("\nThis is a small sample. Treat it as a sanity check, not proof of profit.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true", help="keep running, check once per candle")
    ap.add_argument("--backtest", action="store_true", help="replay strategy on recent data")
    ap.add_argument("--test-telegram", action="store_true", help="send a test message")
    args = ap.parse_args()

    if args.test_telegram:
        send("✅ Test message from your signal bot. Telegram is set up correctly.")
    elif args.backtest:
        backtest()
    elif args.loop:
        while True:
            run_once()
            wait = INTERVAL_MIN * 60 - (time.time() % (INTERVAL_MIN * 60)) + 30
            print(f"Sleeping {int(wait)}s until the next candle...")
            time.sleep(wait)
    else:
        run_once()


if __name__ == "__main__":
    main()
