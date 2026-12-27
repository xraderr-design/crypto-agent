import os
import requests
import ccxt
import pandas as pd
import numpy as np

# ================== SETTINGS (edit these) ==================
PAIRS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT"]
TIMEFRAME = "4h"
CANDLES = 1000
ATR_STOP_MULT = 2.0
RR = 2.0
MAX_HOLD = 30
MIN_TRADES = 15
# ===========================================================

TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
exchange = ccxt.kucoin()

def send(msg):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=20)

def get_data(pair):
    raw = exchange.fetch_ohlcv(pair, TIMEFRAME, limit=CANDLES)
    df = pd.DataFrame(raw, columns=["time", "open", "high", "low", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    return df.reset_index(drop=True)

def add_indicators(df):
    c = df["close"]
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - c.shift()).abs(),
        (df["low"] - c.shift()).abs()
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss)
    df["ema_fast"] = c.ewm(span=20, adjust=False).mean()
    df["ema_slow"] = c.ewm(span=50, adjust=False).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    ma = c.rolling(20).mean()
    sd = c.rolling(20).std()
    df["bb_low"] = ma - 2 * sd
    df["bb_up"] = ma + 2 * sd
    df["hh20"] = df["high"].rolling(20).max().shift()
    df["ll20"] = df["low"].rolling(20).min().shift()
    return df

def sig_breakout(df, i):
    if df["close"][i] > df["hh20"][i]: return 1
    if df["close"][i] < df["ll20"][i]: return -1
    return 0

def sig_rsi(df, i):
    if df["rsi"][i-1] < 30 <= df["rsi"][i]: return 1
    if df["rsi"][i-1] > 70 >= df["rsi"][i]: return -1
    return 0

def sig_ma_trend(df, i):
    up = df["ema_fast"][i] > df["ema_slow"][i]
    was_up = df["ema_fast"][i-1] > df["ema_slow"][i-1]
    if up and not was_up: return 1
    if not up and was_up: return -1
    return 0

def sig_macd(df, i):
    up = df["macd"][i] > df["macd_sig"][i]
    was_up = df["macd"][i-1] > df["macd_sig"][i-1]
    if up and not was_up: return 1
    if not up and was_up: return -1
    return 0

def sig_bollinger(df, i):
    if df["close"][i-1] < df["bb_low"][i-1] and df["close"][i] > df["bb_low"][i]: return 1
    if df["close"][i-1] > df["bb_up"][i-1] and df["close"][i] < df["bb_up"][i]: return -1
    return 0

STRATEGIES = {
    "Breakout": sig_breakout,
    "RSI Reversal": sig_rsi,
    "MA Trend": sig_ma_trend,
    "MACD Momentum": sig_macd,
    "Bollinger Reversion": sig_bollinger,
}

def stats(trades):
    if len(trades) == 0:
        return {"trades": 0, "win_rate": 0, "profit_factor": 0}
    t = np.array(trades)
    wins = t[t > 0].sum()
    losses = -t[t < 0].sum()
    return {
        "trades": len(t),
        "win_rate": round((t > 0).mean() * 100, 1),
        "profit_factor": round(wins / losses, 2) if losses > 0 else 99,
    }

def backtest(df, strat, start, end, direction="forward"):
    d = df.iloc[start:end].copy().reset_index(drop=True)
    if direction == "backward":
        d = d.iloc[::-1].reset_index(drop=True)
        d = add_indicators(d)
    trades = []
    i = 55
    while i < len(d) - 1:
        s = strat(d, i)
        if s != 0 and not np.isnan(d["atr"][i]):
            entry = d["close"][i]
            risk = d["atr"][i] * ATR_STOP_MULT
            stop = entry - s * risk
            target = entry + s * risk * RR
            result = None
            exit_i = i
            for j in range(i + 1, min(i + 1 + MAX_HOLD, len(d))):
                hi, lo = d["high"][j], d["low"][j]
                hit_stop = lo <= stop if s == 1 else hi >= stop
                hit_tp = hi >= target if s == 1 else lo <= target
                if hit_stop:
                    result = -1; exit_i = j; break
                if hit_tp:
                    result = RR; exit_i = j; break
            if result is None:
                exit_i = min(i + MAX_HOLD, len(d) - 1)
                result = s * (d["close"][exit_i] - entry) / risk
            trades.append(result)
            i = exit_i + 1
        else:
            i += 1
    return stats(trades)

def check_pair(pair):
    df = add_indicators(get_data(pair))
    split = int(len(df) * 0.7)
    rows = []
    for name, fn in STRATEGIES.items():
        train = backtest(df, fn, 0, split, "forward")
        back = backtest(df, fn, 0, split, "backward")
        test = backtest(df, fn, split - 60, len(df), "forward")
        rows.append({
            "strategy": name,
            "fwd_win": train["win_rate"], "fwd_trades": train["trades"],
            "back_win": back["win_rate"],
            "test_win": test["win_rate"], "test_trades": test["trades"],
            "test_pf": test["profit_factor"],
        })
    res = pd.DataFrame(rows)
    ok = res[(res["test_pf"] > 1) & (res["test_trades"] >= MIN_TRADES // 2) &
             (res["fwd_trades"] >= MIN_TRADES)]
    if ok.empty:
        return None
    ok = ok.assign(score=(ok["fwd_win"] + ok["back_win"] + ok["test_win"]) / 3)
    best = ok.sort_values("score", ascending=False).iloc[0]
    fn = STRATEGIES[best["strategy"]]
    last = len(df) - 2   # last fully closed candle
    sig = fn(df, last)
    if sig == 0:
        return None
    price = df["close"][last]
    risk = df["atr"][last] * ATR_STOP_MULT
    return {
        "pair": pair,
        "strategy": best["strategy"],
        "win": round(best["score"], 1),
        "pf": best["test_pf"],
        "side": "LONG (buy)" if sig == 1 else "SHORT (sell)",
        "entry": price,
        "stop": price - sig * risk,
        "tp": price + sig * risk * RR,
    }

found = 0
for p in PAIRS:
    try:
        r = check_pair(p)
    except Exception as e:
        print(f"{p} failed: {e}")
        continue
    if r:
        found += 1
        msg = (
            f"SIGNAL: {r['pair']} ({TIMEFRAME})\n"
            f"Strategy: {r['strategy']}\n"
            f"Avg win rate: {r['win']}%  |  Profit factor: {r['pf']}\n"
            f"Side: {r['side']}\n"
            f"Entry: {r['entry']:.4f}\n"
            f"Stop loss: {r['stop']:.4f}\n"
            f"Take profit: {r['tp']:.4f}\n\n"
            f"Research only. Place the stop loss when you enter."
        )
        send(msg)
        print(msg)
    else:
        print(f"{p}: no signal")

print(f"Done. {found} signal(s) sent.")
