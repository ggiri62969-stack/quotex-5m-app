import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from ta.trend import EMAIndicator, ADXIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
import os
import re
from datetime import datetime, time as dtime
import pytz

IST = pytz.timezone("Asia/Kolkata")
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_signal_log.csv")

st.set_page_config(page_title="Quotex 5M Live Analyzer (IST)", layout="wide")
st.title("Quotex 5-Minute Live Market Analyzer & Predictor (IST)")

GLOBAL_STOCKS_AND_ASSETS = {
    # USA
    "🇺🇸 NVIDIA (NVDA)": "NVDA",
    "🇺🇸 Apple (AAPL)": "AAPL",
    "🇺🇸 Microsoft (MSFT)": "MSFT",
    "🇺🇸 Tesla (TSLA)": "TSLA",
    "🇺🇸 Amazon (AMZN)": "AMZN",
    "🇺🇸 Alphabet (GOOGL)": "GOOGL",
    "🇺🇸 S&P 500 (^GSPC)": "^GSPC",
    "🇺🇸 NASDAQ (^IXIC)": "^IXIC",
    # India
    "🇮🇳 Reliance (RELIANCE.NS)": "RELIANCE.NS",
    "🇮🇳 TCS (TCS.NS)": "TCS.NS",
    "🇮🇳 Infosys (INFY.NS)": "INFY.NS",
    "🇮🇳 HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "🇮🇳 NIFTY 50 (^NSEI)": "^NSEI",
    "🇮🇳 BANK NIFTY (^NSEBANK)": "^NSEBANK",
    # UK & Europe
    "🇬🇧 Vodafone (VOD.L)": "VOD.L",
    "🇬🇧 HSBC (HSBA.L)": "HSBA.L",
    "🇩🇪 SAP (SAP.DE)": "SAP.DE",
    "🇫🇷 LVMH (MC.PA)": "MC.PA",
    # Asia-Pacific & Americas
    "🇯🇵 Toyota (7203.T)": "7203.T",
    "🇭🇰 Tencent (0700.HK)": "0700.HK",
    "🇨🇦 Shopify (SHOP.TO)": "SHOP.TO",
    "🇦🇺 BHP (BHP.AX)": "BHP.AX",
    # Commodities / Forex / Crypto
    "🥇 Gold Futures (GC=F)": "GC=F",
    "🥈 Silver Futures (SI=F)": "SI=F",
    "🛢️ Crude Oil (CL=F)": "CL=F",
    "🌍 EUR/USD": "EURUSD=X",
    "🌍 GBP/USD": "GBPUSD=X",
    "🌍 USD/JPY": "USDJPY=X",
    "🌍 AUD/USD": "AUDUSD=X",
    "🪙 BTC/USD": "BTC-USD",
    "🪙 ETH/USD": "ETH-USD",
    "🪙 SOL/USD": "SOL-USD",
    "🪙 BNB/USD": "BNB-USD",
}


def _in_window(now_t: dtime, start_t: dtime, end_t: dtime) -> bool:
    if start_t <= end_t:
        return start_t <= now_t <= end_t
    return now_t >= start_t or now_t <= end_t


def get_market_status(ticker: str, now_ist: datetime) -> tuple[bool, str]:
    t = ticker.strip().upper()
    weekday = now_ist.weekday()  # 0=Mon .. 6=Sun
    now_t = now_ist.time()

    # 24/7 Crypto
    if t.endswith("-USD") or t.endswith("-USDT"):
        return True, "Live"

    # Forex (Mon-Fri 24h approx in IST)
    if t.endswith("=X"):
        if weekday < 5:
            return True, "Live"
        if weekday == 4 and now_t >= dtime(3, 30):
            return True, "Live"
        if weekday == 6 and now_t >= dtime(3, 30):
            return True, "Live"
        return False, "Closed"

    # Weekend check for equity/commodity sessions
    if weekday >= 5:
        return False, "Closed"

    # India (NSE/BSE)
    if t.endswith(".NS") or t.endswith(".BO") or t in {"^NSEI", "^NSEBANK", "^BSESN"}:
        return (True, "Live") if _in_window(now_t, dtime(9, 15), dtime(15, 30)) else (False, "Closed")

    # UK (LSE)
    if t.endswith(".L"):
        return (True, "Live") if _in_window(now_t, dtime(13, 30), dtime(22, 0)) else (False, "Closed")

    # Europe (XETRA / Euronext)
    if t.endswith(".DE") or t.endswith(".PA"):
        return (True, "Live") if _in_window(now_t, dtime(13, 30), dtime(22, 0)) else (False, "Closed")

    # Japan (TSE)
    if t.endswith(".T"):
        return (True, "Live") if _in_window(now_t, dtime(5, 30), dtime(12, 0)) else (False, "Closed")

    # Hong Kong (HKEX)
    if t.endswith(".HK"):
        return (True, "Live") if _in_window(now_t, dtime(7, 0), dtime(13, 30)) else (False, "Closed")

    # Canada (TSX)
    if t.endswith(".TO"):
        return (True, "Live") if _in_window(now_t, dtime(20, 0), dtime(2, 30)) else (False, "Closed")

    # Australia (ASX)
    if t.endswith(".AX"):
        return (True, "Live") if _in_window(now_t, dtime(4, 30), dtime(11, 0)) else (False, "Closed")

    # Commodities (Futures)
    if t.endswith("=F"):
        return (True, "Live") if _in_window(now_t, dtime(4, 30), dtime(3, 30)) else (False, "Closed")

    # Default: US Equities & Indices (IST winter approx)
    return (True, "Live") if _in_window(now_t, dtime(20, 0), dtime(2, 30)) else (False, "Closed")


@st.cache_data(ttl=30, show_spinner=False)
def load_live_candles(ticker: str, bucket_key: str) -> pd.DataFrame:
    df = yf.download(ticker, period="5d", interval="5m", progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    needed = {"Open", "High", "Low", "Close"}
    if not needed.issubset(set(df.columns)):
        return pd.DataFrame()
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if df.empty:
        return pd.DataFrame()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df


def _clean_custom_ticker(raw_text: str) -> str:
    txt = raw_text.strip().upper()
    if not txt:
        return ""
    m = re.search(r"\(([A-Z0-9\.\-\=\^]+)\)", txt)
    if m:
        return m.group(1)
    return txt


st.sidebar.header("Global Live Market Settings")
asset_label_preset = st.sidebar.selectbox(
    "1️⃣ பட்டியலில் இருந்து தேர்ந்தெடு (Select Asset)",
    list(GLOBAL_STOCKS_AND_ASSETS.keys()),
    index=0,
)
raw_custom = st.sidebar.text_input(
    "2️⃣ அல்லது Ticker மட்டும் டைப் செய் (Optional)",
    placeholder="உதாரணம்: MSFT அல்லது RELIANCE.NS",
)
custom_ticker = _clean_custom_ticker(raw_custom)

symbol = custom_ticker if custom_ticker else GLOBAL_STOCKS_AND_ASSETS[asset_label_preset]
asset_label = f"{custom_ticker} (Custom)" if custom_ticker else asset_label_preset

min_confidence = st.sidebar.slider("Signal Threshold (BUY/SELL %)", 55, 95, 75)
adx_min = st.sidebar.slider("Min ADX (Trend Filter)", 10, 40, 20)
payout_pct = st.sidebar.slider("Quotex Payout %", 70, 95, 85)

refresh_sec = st.sidebar.radio("Auto-Refresh Interval", [15, 30], index=1, format_func=lambda s: f"ஒவ்வொரு {s} நொடி")
auto_refresh = st.sidebar.checkbox("Live Auto-Refresh On", value=True)
if st.sidebar.button("🔄 Refresh Now"):
    load_live_candles.clear()
    st.rerun()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = EMAIndicator(out["Close"], window=20).ema_indicator()
    out["ema_slow"] = EMAIndicator(out["Close"], window=50).ema_indicator()
    out["rsi"] = RSIIndicator(out["Close"], window=14).rsi()
    out["adx"] = ADXIndicator(out["High"], out["Low"], out["Close"], window=14).adx()

    macd = MACD(out["Close"])
    out["macd_diff"] = macd.macd_diff()

    bb = BollingerBands(out["Close"], window=20, window_dev=2)
    out["bb_mid"] = bb.bollinger_mavg()
    out["bb_high"] = bb.bollinger_hband()
    out["bb_low"] = bb.bollinger_lband()

    candle_range = (out["High"] - out["Low"]).replace(0, np.nan)
    out["body_ratio"] = ((out["Close"] - out["Open"]).abs() / candle_range).fillna(0)
    return out


def calculate_buy_sell_pct(curr, prev, adx_threshold):
    buy_pts = 0.0
    sell_pts = 0.0

    if curr["ema_fast"] > curr["ema_slow"]:
        buy_pts += 25
    elif curr["ema_fast"] < curr["ema_slow"]:
        sell_pts += 25

    if curr["macd_diff"] > 0 and curr["macd_diff"] > prev["macd_diff"]:
        buy_pts += 20
    elif curr["macd_diff"] < 0 and curr["macd_diff"] < prev["macd_diff"]:
        sell_pts += 20
    elif curr["macd_diff"] > 0:
        buy_pts += 10
    elif curr["macd_diff"] < 0:
        sell_pts += 10

    if 45 <= curr["rsi"] <= 70 and curr["rsi"] > prev["rsi"]:
        buy_pts += 20
    elif 30 <= curr["rsi"] <= 55 and curr["rsi"] < prev["rsi"]:
        sell_pts += 20
    elif curr["rsi"] > 50:
        buy_pts += 8
    else:
        sell_pts += 8

    if curr["Close"] > curr["bb_mid"] and curr["Close"] < curr["bb_high"]:
        buy_pts += 15
    elif curr["Close"] < curr["bb_mid"] and curr["Close"] > curr["bb_low"]:
        sell_pts += 15

    strong_body = curr["body_ratio"] >= 0.45
    strong_trend = curr["adx"] >= adx_threshold
    if curr["Close"] > curr["Open"]:
        buy_pts += 10 + (5 if strong_body else 0) + (5 if strong_trend else 0)
    elif curr["Close"] < curr["Open"]:
        sell_pts += 10 + (5 if strong_body else 0) + (5 if strong_trend else 0)

    total = buy_pts + sell_pts
    if total == 0:
        return 50.0, 50.0
    return round((buy_pts / total) * 100, 1), round((sell_pts / total) * 100, 1)


def update_and_record_live_log(symbol_ticker: str, df_ind: pd.DataFrame, buy_p: float, sell_p: float, threshold: int):
    cols = ["symbol", "candle_start_ist", "window_end_ist", "signal", "conf_pct", "entry_ref_close", "exit_close", "result"]
    if os.path.exists(LOG_FILE):
        try:
            log_df = pd.read_csv(LOG_FILE)
            for c in cols:
                if c not in log_df.columns:
                    log_df[c] = np.nan
        except Exception:
            log_df = pd.DataFrame(columns=cols)
    else:
        log_df = pd.DataFrame(columns=cols)

    closed_slice = df_ind.iloc[:-1]
    price_map = {idx.isoformat(): float(row["Close"]) for idx, row in closed_slice.iterrows()}

    for i, r in log_df.iterrows():
        if r.get("result") == "PENDING":
            end_iso = r.get("window_end_ist")
            if end_iso in price_map:
                exit_c = price_map[end_iso]
                entry_c = float(r["entry_ref_close"])
                log_df.at[i, "exit_close"] = exit_c
                if r["signal"] == "BUY":
                    log_df.at[i, "result"] = "WIN" if exit_c > entry_c else "LOSS"
                elif r["signal"] == "SELL":
                    log_df.at[i, "result"] = "WIN" if exit_c < entry_c else "LOSS"

    last_closed = df_ind.iloc[-2]
    start_ts = last_closed.name
    end_ts = start_ts + pd.Timedelta(minutes=5)
    start_iso = start_ts.isoformat()
    end_iso = end_ts.isoformat()

    if buy_p >= threshold and buy_p > sell_p:
        sig, conf = "BUY", buy_p
    elif sell_p >= threshold and sell_p > buy_p:
        sig, conf = "SELL", sell_p
    else:
        sig, conf = "WAIT", max(buy_p, sell_p)

    exists = (
        (log_df["symbol"] == symbol_ticker) & (log_df["candle_start_ist"] == start_iso)
    ).any() if len(log_df) > 0 else False

    if not exists and sig in ("BUY", "SELL"):
        new_row = pd.DataFrame([{
            "symbol": symbol_ticker,
            "candle_start_ist": start_iso,
            "window_end_ist": end_iso,
            "signal": sig,
            "conf_pct": conf,
            "entry_ref_close": float(last_closed["Close"]),
            "exit_close": np.nan,
            "result": "PENDING",
        }])
        log_df = pd.concat([log_df, new_row], ignore_index=True)

    try:
        log_df.to_csv(LOG_FILE, index=False)
    except Exception:
        pass
    return log_df


def _render_view(sym: str, label: str, threshold: int, adx_th: int, payout: int):
    now_ist_dt = datetime.now(IST)
    is_open, status_label = get_market_status(sym, now_ist_dt)

    st.caption(
        f"இந்திய நேரம் (IST): **{now_ist_dt.strftime('%d-%m-%Y %I:%M:%S %p IST')}** | "
        f"Asset: **`{sym}`** | Status: **`{status_label}`**"
    )

    if not is_open:
        st.warning(f"Market Status: **Closed** — `{label}` (`{sym}`) இப்போது சந்தை மூடியிருப்பதால் Candle காட்டப்படவில்லை.")
        return

    st.success(f"Market Status: **Live** — `{label}` (`{sym}`)")

    bucket_min = (now_ist_dt.minute // 5) * 5
    bucket_key = f"{now_ist_dt.strftime('%Y-%m-%d_%H')}:{bucket_min:02d}"

    try:
        df_raw = load_live_candles(sym, bucket_key)
    except Exception as e:
        st.error(f"Live data fetch error: {e}")
        return

    if df_raw.empty or len(df_raw) < 60:
        st.warning(f"`{sym}`-க்கு போதுமான 5-நிமிட candle data இப்போது கிடைக்கவில்லை.")
        return

    df = add_indicators(df_raw).dropna().copy()
    if len(df) < 4:
        st.warning("Indicators கணக்கிட போதுமான தரவு இல்லை.")
        return

    curr_closed = df.iloc[-2]
    prev_closed = df.iloc[-3]
    live_candle = df.iloc[-1]

    buy_pct, sell_pct = calculate_buy_sell_pct(curr_closed, prev_closed, adx_th)
    closed_start_str = curr_closed.name.strftime("%I:%M %p")
    active_window_start = (curr_closed.name + pd.Timedelta(minutes=5)).strftime("%I:%M %p")
    active_window_end = (curr_closed.name + pd.Timedelta(minutes=10)).strftime("%I:%M %p")

    if buy_pct >= threshold and buy_pct > sell_pct:
        action, banner_color = "BUY (CALL ⬆️)", "success"
    elif sell_pct >= threshold and sell_pct > buy_pct:
        action, banner_color = "SELL (PUT ⬇️)", "error"
    else:
        action, banner_color = "WAIT (Threshold கீழே உள்ளது)", "info"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Live Price", f"{float(live_candle['Close']):.5f}")
    m2.metric("BUY %", f"{buy_pct:.1f}%")
    m3.metric("SELL %", f"{sell_pct:.1f}%")
    m4.metric("Active 5M Window", f"{active_window_start}–{active_window_end}")

    signal_text = (
        f"### முடிவு: **{action}**\n"
        f"முடிந்த கேண்டில்: `{closed_start_str}` → நடப்பு 5M கேண்டில்: **`{active_window_start} – {active_window_end} IST`** "
        f"| **BUY: {buy_pct:.1f}%** | **SELL: {sell_pct:.1f}%**"
    )
    if banner_color == "success":
        st.success(signal_text)
    elif banner_color == "error":
        st.error(signal_text)
    else:
        st.info(signal_text)

    pb1, pb2 = st.columns(2)
    with pb1:
        st.write(f"**BUY வாய்ப்பு: {buy_pct:.1f}%**")
        st.progress(int(min(max(buy_pct, 0), 100)))
    with pb2:
        st.write(f"**SELL வாய்ப்பு: {sell_pct:.1f}%**")
        st.progress(int(min(max(sell_pct, 0), 100)))

    plot_df = df.tail(80)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df["Open"],
        high=plot_df["High"],
        low=plot_df["Low"],
        close=plot_df["Close"],
        name="5M Candles (IST)",
    ))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["ema_fast"], name="EMA 20", line=dict(color="#ffa726", width=1.5)))
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["ema_slow"], name="EMA 50", line=dict(color="#42a5f5", width=1.5)))

    y_min = float(plot_df["Low"].min()) * 0.9994
    y_max = float(plot_df["High"].max()) * 1.0006
    fig.update_layout(
        title=f"{label} — 5M Live Candlestick Chart (IST)",
        xaxis_title="Time (IST)",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        yaxis=dict(range=[y_min, y_max]),
        template="plotly_dark",
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Live Signal Verification (முடிந்த கேண்டில்களின் உண்மைச் சரிபார்ப்பு)")
    log_df = update_and_record_live_log(sym, df, buy_pct, sell_pct, threshold)
    sym_log = log_df[log_df["symbol"] == sym].copy()

    verified = sym_log[sym_log["result"].isin(["WIN", "LOSS"])]
    v_wins = int((verified["result"] == "WIN").sum())
    v_losses = int((verified["result"] == "LOSS").sum())
    v_total = v_wins + v_losses
    v_wr = round((v_wins / v_total) * 100, 1) if v_total > 0 else 0.0
    breakeven = round((100 / (100 + payout)) * 100, 1)

    st.write(
        f"**Live Verified:** {v_total} | **WIN:** {v_wins} | **LOSS:** {v_losses} | "
        f"**Live Win Rate:** `{v_wr}%` | **Break-even ({payout}%):** `{breakeven}%`"
    )
    if len(sym_log) > 0:
        st.dataframe(sym_log.tail(10).iloc[::-1], use_container_width=True)
    else:
        st.caption("Threshold-ஐத் தாண்டும் BUY/SELL சிக்னல் வந்ததும் இங்கே live log பதிவாகும்.")


if auto_refresh and hasattr(st, "fragment"):
    @st.fragment(run_every=refresh_sec)
    def _live_fragment():
        _render_view(symbol, asset_label, min_confidence, adx_min, payout_pct)

    _live_fragment()
else:
    _render_view(symbol, asset_label, min_confidence, adx_min, payout_pct)