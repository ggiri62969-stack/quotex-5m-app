import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from ta.trend import EMAIndicator, ADXIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
import time
import os
import urllib.parse
from datetime import datetime
import pytz

IST = pytz.timezone("Asia/Kolkata")
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_signal_log.csv")

st.set_page_config(
    page_title="Quotex 5M Live Analyzer (IST)",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Mobile-friendly CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .stButton > button, .stDownloadButton > button, .wa-btn {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
    }
    .wa-btn {
        display: inline-block;
        text-align: center;
        background-color: #25D366;
        color: #ffffff !important;
        padding: 0.55rem 1rem;
        text-decoration: none;
        margin-top: 0.25rem;
    }
    .wa-btn:hover { background-color: #1ebe5d; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Quotex 5M Live Analyzer & Predictor (IST)")

LIVE_ASSETS = {
    "BTC/USD (24/7 Live Crypto)": "BTC-USD",
    "ETH/USD (24/7 Live Crypto)": "ETH-USD",
    "SOL/USD (24/7 Live Crypto)": "SOL-USD",
    "BNB/USD (24/7 Live Crypto)": "BNB-USD",
    "EUR/USD (Mon-Fri Live Forex)": "EURUSD=X",
    "GBP/USD (Mon-Fri Live Forex)": "GBPUSD=X",
    "USD/JPY (Mon-Fri Live Forex)": "USDJPY=X",
    "AUD/USD (Mon-Fri Live Forex)": "AUDUSD=X",
}

st.sidebar.header("Live Market Settings")
asset_label = st.sidebar.selectbox("Live Asset தேர்ந்தெடுக்கவும்", list(LIVE_ASSETS.keys()), index=0)
symbol = LIVE_ASSETS[asset_label]
min_confidence = st.sidebar.slider("Signal Threshold (BUY/SELL %)", 55, 95, 75)
adx_min = st.sidebar.slider("Min ADX (Trend Filter)", 10, 40, 20)
payout_pct = st.sidebar.slider("Quotex Payout %", 70, 95, 85)
refresh_sec = st.sidebar.radio("Auto-Refresh Interval", [15, 30], index=0, format_func=lambda s: f"ஒவ்வொரு {s} நொடி")
auto_refresh = st.sidebar.checkbox("Live Auto-Refresh On", value=True)

now_ist_dt = datetime.now(IST)
st.caption(f"இந்திய நேரம் (IST): **{now_ist_dt.strftime('%d-%m-%Y %I:%M:%S %p IST')}** | 5M Window: `00, 05, 10, 15...`")

@st.cache_data(ttl=12)
def load_live_candles(ticker: str, bucket_key: str):
    df = yf.download(ticker, period="5d", interval="5m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna().copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)
    return df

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

    # 1. EMA Trend (25)
    if curr["ema_fast"] > curr["ema_slow"]:
        buy_pts += 25
    elif curr["ema_fast"] < curr["ema_slow"]:
        sell_pts += 25

    # 2. MACD Momentum (20)
    if curr["macd_diff"] > 0 and curr["macd_diff"] > prev["macd_diff"]:
        buy_pts += 20
    elif curr["macd_diff"] < 0 and curr["macd_diff"] < prev["macd_diff"]:
        sell_pts += 20
    elif curr["macd_diff"] > 0:
        buy_pts += 10
    elif curr["macd_diff"] < 0:
        sell_pts += 10

    # 3. RSI Zone & Slope (20)
    if 45 <= curr["rsi"] <= 70 and curr["rsi"] > prev["rsi"]:
        buy_pts += 20
    elif 30 <= curr["rsi"] <= 55 and curr["rsi"] < prev["rsi"]:
        sell_pts += 20
    elif curr["rsi"] > 50:
        buy_pts += 8
    else:
        sell_pts += 8

    # 4. Bollinger Band Position (15)
    if curr["bb_mid"] < curr["Close"] < curr["bb_high"]:
        buy_pts += 15
    elif curr["bb_low"] < curr["Close"] < curr["bb_mid"]:
        sell_pts += 15

    # 5. Candle Color + Body Strength + ADX (20)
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

bucket_min = (now_ist_dt.minute // 5) * 5
bucket_key = f"{now_ist_dt.strftime('%Y-%m-%d_%H')}:{bucket_min:02d}"

try:
    df_raw = load_live_candles(symbol, bucket_key)
except Exception as e:
    st.error(f"Live data fetch error: {e}")
    st.stop()

if len(df_raw) < 60:
    st.error("Live 5-நிமிட கேண்டில் டேட்டா போதுமானதாக இல்லை. வேறு Live Asset-ஐத் தேர்ந்தெடுக்கவும்.")
    st.stop()

df = add_indicators(df_raw).dropna().copy()
curr_closed = df.iloc[-2]
prev_closed = df.iloc[-3]
live_candle = df.iloc[-1]

buy_pct, sell_pct = calculate_buy_sell_pct(curr_closed, prev_closed, adx_min)
closed_start_str = curr_closed.name.strftime("%I:%M %p")
active_window_start = (curr_closed.name + pd.Timedelta(minutes=5)).strftime("%I:%M %p")
active_window_end = (curr_closed.name + pd.Timedelta(minutes=10)).strftime("%I:%M %p")

if buy_pct >= min_confidence and buy_pct > sell_pct:
    action, banner_color = "BUY (CALL ⬆️)", "success"
    short_action = "BUY"
elif sell_pct >= min_confidence and sell_pct > buy_pct:
    action, banner_color = "SELL (PUT ⬇️)", "error"
    short_action = "SELL"
else:
    action, banner_color = "WAIT (Threshold கீழே உள்ளது)", "info"
    short_action = "WAIT"

# Top Metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("Live Price", f"{live_candle['Close']:.5f}")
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

# Probability bars
pb1, pb2 = st.columns(2)
with pb1:
    st.write(f"**BUY வாய்ப்பு: {buy_pct:.1f}%**")
    st.progress(int(min(max(buy_pct, 0), 100)))
with pb2:
    st.write(f"**SELL வாய்ப்பு: {sell_pct:.1f}%**")
    st.progress(int(min(max(sell_pct, 0), 100)))

# WhatsApp Share Button
wa_msg = (
    f"Quotex 5M Live Signal (IST)\n"
    f"Asset: {asset_label}\n"
    f"Window: {active_window_start} - {active_window_end} IST\n"
    f"Signal: {short_action}\n"
    f"BUY: {buy_pct:.1f}% | SELL: {sell_pct:.1f}%\n"
    f"Live Price: {live_candle['Close']:.5f}"
)
wa_url = "https://wa.me/?text=" + urllib.parse.quote(wa_msg)

# Action Buttons (WhatsApp Share + Log Download)
log_df = update_and_record_live_log(symbol, df, buy_pct, sell_pct, min_confidence)
sym_log = log_df[log_df["symbol"] == symbol].copy()

ac1, ac2 = st.columns(2)
with ac1:
    st.markdown(f'<a class="wa-btn" href="{wa_url}" target="_blank">📲 WhatsApp-ல் சிக்னலை Share செய்</a>', unsafe_allow_html=True)
with ac2:
    csv_bytes = sym_log.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Live Log CSV Download",
        data=csv_bytes,
        file_name=f"{symbol.replace('=','_')}_live_log.csv",
        mime="text/csv",
    )

# Candlestick Chart
plot_df = df.tail(80)
fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=plot_df.index,
    open=plot_df["Open"],
    high=plot_df["High"],
    low=plot_df["Low"],
    close=plot_df["Close"],
    name="5M Candles (IST)"
))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["ema_fast"], name="EMA 20", line=dict(color="#ffa726", width=1.5)))
fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["ema_slow"], name="EMA 50", line=dict(color="#42a5f5", width=1.5)))

y_min = plot_df["Low"].min() * 0.9994
y_max = plot_df["High"].max() * 1.0006
fig.update_layout(
    title=f"{asset_label} — 5M Live Candlestick Chart (IST)",
    xaxis_title="Time (IST)",
    yaxis_title="Price",
    xaxis_rangeslider_visible=False,
    yaxis=dict(range=[y_min, y_max]),
    template="plotly_dark",
    height=460,
    margin=dict(l=10, r=10, t=45, b=10),
)
st.plotly_chart(fig, use_container_width=True)

# Live Verification Table
st.subheader("Live Signal Verification (முடிந்த கேண்டில்களின் சரிபார்ப்பு)")
verified = sym_log[sym_log["result"].isin(["WIN", "LOSS"])]
v_wins = int((verified["result"] == "WIN").sum())
v_losses = int((verified["result"] == "LOSS").sum())
v_total = v_wins + v_losses
v_wr = round((v_wins / v_total) * 100, 1) if v_total > 0 else 0.0
breakeven = round((100 / (100 + payout_pct)) * 100, 1)

st.write(
    f"**Live Verified:** {v_total} | **WIN:** {v_wins} | **LOSS:** {v_losses} | "
    f"**Live Win Rate:** `{v_wr}%` | **Break-even ({payout_pct}%):** `{breakeven}%`"
)
if len(sym_log) > 0:
    st.dataframe(sym_log.tail(10).iloc[::-1], use_container_width=True)
else:
    st.caption("Threshold-ஐத் தாண்டும் BUY/SELL சிக்னல் வந்ததும் இங்கே live log பதிவாகும்.")

st.caption("குறிப்பு: BUY/SELL % என்பது 5 இண்டிகேட்டர்களின் Confluence Score மட்டுமே; 100% உத்தரவாதம் இல்லை. Demo Account-ல் மட்டுமே சோதிக்கவும்.")

if auto_refresh:
    time.sleep(refresh_sec)
    st.rerun()
