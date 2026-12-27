import streamlit as st
import ccxt
import pandas as pd
import numpy as np

st.set_page_config(page_title="Crypto Strategy Agent", layout="centered")
st.title("Crypto Strategy Agent")
st.caption("Research tool only, not financial advice. Place trades manually and always use the stop loss.")

# ================== SIDEBAR SETTINGS ==================
st.sidebar.header("Settings")
TIMEFRAME = st.sidebar.selectbox("Timeframe", ["1h", "4h", "1d"], index=1)
CANDLES = st.sidebar.slider("Candles of history", 500, 1500, 1000, step=100)
ATR_STOP_MULT = st.sidebar.slider("Stop loss distance (x ATR)", 1.0, 4.0, 2.0, step=0.5)
RR = st.sidebar.slider("Reward to risk", 1.0, 4.0, 2.0, step=0.5)
MAX_HOLD = 30
MIN_TRADES = 15

# ================== DATA ==================
@st.cache_data(ttl=300)
def get_data(pair, timeframe, limit):
    exchange = ccxt.kucoin()
    raw = exchange.fetch_ohlcv(pair, timeframe, limit=limit)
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

# ================== STRATEGIES ==================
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

# ================== BACKTEST ==================
def stats(trades):
    if len(trades) == 0:
        return {"trades": 0, "win_rate": 0, "profit_factor": 0, "total_R": 0}
    t = np.array(trades)
    wins = t[t > 0].sum()
    losses = -t[t < 0].sum()
    return {
        "trades": len(t),
        "win_rate": round((t > 0).mean() * 100, 1),
        "profit_factor": round(wins / losses, 2) if losses > 0 else 99,
        "total_R": round(t.sum(), 1),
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

# ================== ANALYZE ONE PAIR ==================
def analyze(pair):
    st.subheader(pair)
    try:
        df = add_indicators(get_data(pair, TIMEFRAME, CANDLES))
    except Exception as e:
        st.error(f"Could not load {pair}. Check the spelling, for example BTC/USDT. ({e})")
        return
    split = int(len(df) * 0.7)
    rows = []
    for name, fn in STRATEGIES.items():
        train = backtest(df, fn, 0, split, "forward")
        back = backtest(df, fn, 0, split, "backward")
        test = backtest(df, fn, split - 60, len(df), "forward")
        rows.append({
            "strategy": name,
            "fwd_win%": train["win_rate"], "fwd_trades": train["trades"],
            "back_win%": back["win_rate"],
            "test_win%": test["win_rate"], "test_trades": test["trades"],
            "test_PF": test["profit_factor"], "test_R": test["total_R"],
        })
    res = pd.DataFrame(rows)
    with st.expander("See all five strategies"):
        st.dataframe(res, use_container_width=True)

    ok = res[(res["test_PF"] > 1) & (res["test_trades"] >= MIN_TRADES // 2) &
             (res["fwd_trades"] >= MIN_TRADES)]
    if ok.empty:
        st.warning("No strategy held up on unseen data for this pair. Better to skip it.")
        return
    ok = ok.assign(score=(ok["fwd_win%"] + ok["back_win%"] + ok["test_win%"]) / 3)
    best = ok.sort_values("score", ascending=False).iloc[0]
    st.success(f"Best strategy: {best['strategy']}  |  Average win rate: {best['score']:.1f}%  |  Profit factor on unseen data: {best['test_PF']}")

    fn = STRATEGIES[best["strategy"]]
    last = len(df) - 2
    sig = fn(df, last)
    price = df["close"][last]
    atr = df["atr"][last]
    if sig == 0:
        st.info(f"No fresh signal right now. Last close: {price:.4f}. Wait for one.")
        return
    risk = atr * ATR_STOP_MULT
    side = "LONG (buy)" if sig == 1 else "SHORT (sell)"
    st.markdown(f"### Signal: {side}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Entry", f"{price:.4f}")
    c2.metric("Stop loss", f"{price - sig * risk:.4f}")
    c3.metric("Take profit", f"{price + sig * risk * RR:.4f}")

# ================== PAGE ==================
DEFAULT_PAIR = "BTC/USDT"
text = st.text_input(
    "Pairs to analyze (separate with commas)",
    value=DEFAULT_PAIR,
    help="Example: ETH/USDT, SOL/USDT, XRP/USDT"
)

if st.button("Run analysis"):
    pairs = [p.strip().upper() for p in text.split(",") if p.strip()]
    if not pairs:
        st.error("Type at least one pair.")
    for p in pairs:
        with st.spinner(f"Analyzing {p}..."):
            analyze(p)
