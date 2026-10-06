# ============================================================
# dashboard.py — AI Trading System
#   Three PPO bots (V40 / V40 Next / V200) + market-risk filter
#   + volume & factor analysis + Claude news sentiment
#
# Run:  streamlit run dashboard.py
# ============================================================

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from stable_baselines3 import PPO

from backtest import buy_and_hold, index_growth, run_backtest, signal_outcomes
from config import BOTS, INITIAL_CAPITAL, SENTIMENT_MODEL, TRANSACTION_COST
from data import DataUnavailable, build_features, load_market, load_prices, load_universe
from evaluate import read_metadata
from factors import BEARISH, BULLISH, chaikin_money_flow, on_balance_volume
from factors import analyze as analyze_factors
from market_regime import (CAUTION, RISK_OFF, RISK_ON, breadth_series, current_regime,
                           regime_history, risk_off_mask)
from news_sentiment import MARKET, get_sentiment, llm_available
from verdict import final_verdict

st.set_page_config(page_title="AI Trading System", page_icon="📈", layout="wide")

GREEN, RED, AMBER, GREY, BLUE, PURPLE = "#00C853", "#F44336", "#FFC107", "#9E9E9E", "#2196F3", "#AB47BC"
SIGNAL_STYLE = {"BUY": ("🟢", GREEN), "HOLD": ("🟡", AMBER), "SELL": ("🔴", RED), "WAIT": ("⚪", GREY)}
REGIME_STYLE = {RISK_ON: ("🟢", GREEN, "Risk-on"), CAUTION: ("🟡", AMBER, "Caution"),
                RISK_OFF: ("🔴", RED, "Risk-off")}
WINDOWS = {"Out-of-sample year only": None, "Last 2 years": 2, "Last 5 years": 5, "All history": 99}
APP_DIR = os.path.dirname(os.path.abspath(__file__))


def inr(x, decimals=0):
    """₹ with Indian digit grouping: ₹1,00,000 / ₹12,34,567.89"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    sign = "-" if x < 0 else ""
    whole, _, frac = f"{abs(x):.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = [head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1]
        whole = ",".join(groups) + "," + tail
    return f"{sign}₹{whole}" + (f".{frac}" if frac else "")


def pct(x, decimals=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{decimals}f}%"


# ============================================================
# Cached loaders
# ============================================================
@st.cache_resource(show_spinner=False)
def load_model(path, mtime):            # mtime in the key reloads after retraining
    return PPO.load(path, device="cpu")


@st.cache_data(ttl=3600, show_spinner=False)
def get_market(force=False):
    return load_market(force_refresh=force)


@st.cache_data(ttl=3600, show_spinner=False)
def get_stock(ticker, force=False):
    return build_features(load_prices(ticker, force_refresh=force), get_market())


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_breadth(bot_key):
    frames, _ = load_universe(BOTS[bot_key].universe, get_market(), max_age_hours=24)
    return breadth_series(frames)


@st.cache_data(ttl=900, show_spinner=False)
def get_news(ticker, force=False):
    return get_sentiment(ticker, force_refresh=force)


# ============================================================
# Sidebar
# ============================================================
st.sidebar.title("⚙️ Settings")
bot_key = st.sidebar.radio("Bot", list(BOTS),
                           format_func=lambda k: f"{BOTS[k].name} · {len(BOTS[k].universe)} stocks")
bot = BOTS[bot_key]
stocks = sorted(bot.universe)
ticker = st.sidebar.selectbox("Stock", stocks, key=f"stock_{bot_key}")
capital = st.sidebar.number_input("Capital (₹)", min_value=10_000, value=INITIAL_CAPITAL, step=10_000)
window = st.sidebar.selectbox("Backtest period", list(WINDOWS), index=1)
use_filter = st.sidebar.toggle("Market-risk filter (crash guard)", value=True,
                               help="Blocks new buys and exits positions when the market regime is RISK-OFF.")
use_news = st.sidebar.toggle("News sentiment", value=True)

if st.sidebar.button("🔄 Refresh prices & news", width="stretch"):
    st.cache_data.clear()
    st.session_state["force_refresh"] = True
force = st.session_state.pop("force_refresh", False)

st.sidebar.divider()
st.sidebar.markdown("### 🤖 Bots")
for b in BOTS.values():
    meta = read_metadata(b)
    if os.path.exists(b.model_path + ".zip") and meta:
        st.sidebar.caption(f"✅ **{b.name}** — {meta.get('total_timesteps', 0):,} steps, "
                           f"trained {str(meta.get('trained_at', ''))[:10]}")
    else:
        st.sidebar.caption(f"⚠️ **{b.name}** — not trained (`python train.py --bot {b.key}`)")

st.sidebar.divider()
st.sidebar.markdown("### 🔁 Retrain")
extra_steps = st.sidebar.selectbox("Additional timesteps", [100_000, 300_000, 500_000, 1_000_000], index=1,
                                   format_func=lambda n: f"{n:,}")
log_path = os.path.join(APP_DIR, "logs", f"train_{bot.key}.log")
if st.sidebar.button(f"Continue training {bot.name}", type="primary", width="stretch"):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        subprocess.Popen([sys.executable, "train.py", "--bot", bot.key, "--steps", str(extra_steps), "--resume"],
                         cwd=APP_DIR, stdout=log, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    st.sidebar.success("Training started in the background. The dashboard picks up the new model "
                       "automatically when it's saved.")
if os.path.exists(log_path):
    with st.sidebar.expander("Training log"):
        with open(log_path, encoding="utf-8", errors="replace") as f:
            st.code("".join(f.readlines()[-12:]) or "(starting…)")

# ============================================================
# Load everything
# ============================================================
st.title("📈 AI Trading System")
st.caption("PPO reinforcement-learning bots · market-risk filter · volume & factor analysis · "
           "Claude news sentiment")

model_file = bot.model_path + ".zip"
if not os.path.exists(model_file):
    st.warning(f"{bot.name} hasn't been trained yet. Run this in the project folder:")
    st.code(f"python train.py --bot {bot.key}")
    st.stop()
model = load_model(bot.model_path, os.path.getmtime(model_file))
meta = read_metadata(bot)

try:
    with st.spinner("Loading prices…"):
        market = get_market(force)
        df = get_stock(ticker, force)
    with st.spinner("Scoring the market regime…"):
        breadth = get_breadth(bot.key)
except DataUnavailable as e:
    st.error(f"{e}. Try another stock or refresh.")
    st.stop()

if len(df) < 60:
    st.error(f"Not enough price history for {ticker} yet ({len(df)} usable days).")
    st.stop()

history = regime_history(market, breadth)
regime = current_regime(market, history)
risk_off = risk_off_mask(history) if use_filter else None

test_start = pd.Timestamp(meta["test_start"]) if meta.get("test_start") else None
years = WINDOWS[window]
start = (test_start or df.index[-1] - pd.DateOffset(years=1)) if years is None \
    else df.index[-1] - pd.DateOffset(years=years)
start = max(pd.Timestamp(start), df.index[0])

result = run_backtest(model, df, start, capital, TRANSACTION_COST, risk_off)
plain = run_backtest(model, df, start, capital, TRANSACTION_COST) if use_filter else result
daily = result["daily"]
bh = buy_and_hold(df, start, capital)
nifty_curve = index_growth(market, daily.index, capital)

stock_news = market_news = None
if use_news:
    with st.spinner("Reading the news…" + (" (Claude)" if llm_available() else "")):
        stock_news = get_news(ticker, force)
        market_news = get_news(MARKET, force)

verdict = final_verdict(result["live"], regime["state"] if use_filter else None, stock_news, market_news)

# ============================================================
# Header + verdict
# ============================================================
last_date, last_close = df.index[-1], float(df["Close"].iloc[-1])
age = (pd.Timestamp.now().normalize() - last_date.normalize()).days
st.markdown(f"### {ticker} &nbsp;·&nbsp; {bot.name}")
st.markdown(f"Last close **{inr(last_close, 2)}** on **{last_date:%d %b %Y}**")
if age > 4:
    st.warning(f"Price data is {age} days old — press **Refresh prices & news**.")

icon, color = SIGNAL_STYLE[verdict["signal"]]
st.markdown(f"""
<div style='background:{color}1F; border:2px solid {color}; border-radius:16px; padding:22px;
text-align:center; margin:8px 0 16px 0'>
  <div style='font-size:48px; line-height:1'>{icon}</div>
  <div style='font-size:34px; font-weight:700; color:{color}; margin-top:6px'>{verdict["signal"]}</div>
  <div style='opacity:.75; font-size:14px; margin-top:6px'>
    Call for the next session, from the close of {last_date:%d %b %Y} · conviction: <b>{verdict["conviction"]}</b>
  </div>
</div>""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    live = result["live"]
    b_icon, _ = SIGNAL_STYLE[verdict["bot_signal"]]
    st.markdown(f"**🤖 PPO bot:** {b_icon} {verdict['bot_signal']}")
    pos = result["open_position"]
    if pos:
        st.caption(f"In position since {pos['entry_date']:%d %b %Y} @ {inr(pos['entry_price'], 2)} "
                   f"({pct(pos['unrealised_pnl'] / pos['invested'] * 100)} incl. costs)")
    else:
        st.caption("In cash")
    if live["probabilities"]:
        p = live["probabilities"]
        if live["holding"]:
            st.caption(f"Policy: keep {p['HOLD'] + p['BUY']:.0%} · sell {p['SELL']:.0%}")
        else:
            st.caption(f"Policy: buy {p['BUY']:.0%} · stay out {p['HOLD'] + p['SELL']:.0%}")
with c2:
    r_icon, _, r_label = REGIME_STYLE[regime["state"]]
    st.markdown(f"**🌐 Market regime:** {r_icon} {r_label} ({regime['score']}/10)")
    st.caption("Crash guard " + ("**on**" if use_filter else "**off** — shown for information only"))
with c3:
    if stock_news:
        src = "Claude" if stock_news["source"] == "claude" else "keyword fallback"
        st.markdown(f"**📰 News:** {stock_news['label']} ({stock_news['score']:+d})")
        st.caption(f"{src} · confidence {stock_news['confidence']} · {len(stock_news['headlines'])} headlines")
    else:
        st.markdown("**📰 News:** off")

with st.expander("Why this call?", expanded=True):
    for r in verdict["reasons"]:
        st.markdown(f"- {r}")

st.divider()

tab_chart, tab_money, tab_regime, tab_factors, tab_news, tab_report = st.tabs([
    "📈 Signals", "💰 ₹ Growth", "🌐 Market regime", "📊 Volume & factors", "📰 News sentiment",
    "🧪 Bot report card"])

# ============================================================
# Tab 1 — price chart with executed signals
# ============================================================
with tab_chart:
    sim = df[df.index >= start]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=sim.index, open=sim["Open"], high=sim["High"], low=sim["Low"],
                                 close=sim["Close"], name="Price", increasing_line_color="#26A69A",
                                 decreasing_line_color="#EF5350"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sim.index, y=sim["MA50"], name="50-DMA",
                             line=dict(color=BLUE, width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sim.index, y=sim["MA200"], name="200-DMA",
                             line=dict(color=PURPLE, width=1)), row=1, col=1)

    trades = result["trades"]
    periods = [(t["entry_date"], t["exit_date"]) for _, t in trades.iterrows()] if len(trades) else []
    if result["open_position"]:
        periods.append((result["open_position"]["entry_date"], sim.index[-1]))
    for a, b in periods:
        fig.add_vrect(x0=a, x1=b, fillcolor=GREEN, opacity=0.07, line_width=0, row=1, col=1)

    buys = daily[daily["event"] == "BUY"]
    sells = daily[daily["event"] == "SELL"]
    if len(buys):
        fig.add_trace(go.Scatter(
            x=buys.index, y=buys["fill_price"], mode="markers", name="BUY (filled)",
            marker=dict(symbol="triangle-up", size=13, color=GREEN, line=dict(width=1, color="white")),
            customdata=buys["shares"],
            hovertemplate="BUY %{customdata} shares @ ₹%{y:,.2f}<extra></extra>"), row=1, col=1)
    if len(sells):
        fig.add_trace(go.Scatter(
            x=sells.index, y=sells["fill_price"], mode="markers", name="SELL (filled)",
            marker=dict(symbol="triangle-down", size=13, color=RED, line=dict(width=1, color="white")),
            hovertemplate="SELL @ ₹%{y:,.2f}<extra></extra>"), row=1, col=1)
    blocked = daily[daily["note"].fillna("").str.startswith("BUY blocked")]
    if len(blocked):
        fig.add_trace(go.Scatter(
            x=blocked.index, y=blocked["close"], mode="markers", name="BUY blocked (risk-off)",
            marker=dict(symbol="x", size=8, color=GREY),
            hovertemplate="Bot wanted to BUY; crash guard blocked it<extra></extra>"), row=1, col=1)

    vol_colors = np.where(sim["Close"] >= sim["Open"], "#26A69A", "#EF5350")
    fig.add_trace(go.Bar(x=sim.index, y=sim["Volume"], marker_color=vol_colors, name="Volume",
                         showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=sim.index, y=sim["VolMA20"], name="Vol 20-day avg",
                             line=dict(color=AMBER, width=1), showlegend=False), row=2, col=1)
    if test_start is not None and sim.index[0] < test_start <= sim.index[-1]:
        fig.add_vline(x=test_start, line_dash="dot", line_color=BLUE)
        fig.add_annotation(x=test_start, y=1, yref="paper", text="Out-of-sample →", showarrow=False,
                           xanchor="left", font=dict(color=BLUE))
    fig.update_layout(height=620, hovermode="x unified", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.06), margin=dict(l=0, r=0, t=40, b=0))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, width="stretch", key=f"price_{bot_key}_{ticker}")
    st.caption("Markers sit at the actual fill: the bot decides at a day's close and trades at the next "
               "day's open. Green bands = periods the bot held the stock. "
               + ("Results left of the dotted line are in-sample (the bot trained on that period)."
                  if test_start is not None and sim.index[0] < test_start else ""))

# ============================================================
# Tab 2 — what ₹ capital became
# ============================================================
with tab_money:
    m = result["metrics"]
    bh_final = float(bh.iloc[-1])
    nifty_final = float(nifty_curve.iloc[-1])
    st.markdown(f"#### {inr(capital)} invested on {daily.index[0]:%d %b %Y} → today")
    cols = st.columns(4 if use_filter else 3)
    cols[0].metric("Following the bot" + (" + crash guard" if use_filter else ""),
                   inr(m["final_value"]), pct(m["total_return_pct"]))
    cols[1].metric(f"Buy & hold {ticker.split('.')[0]}", inr(bh_final), pct((bh_final / capital - 1) * 100))
    cols[2].metric("NIFTY 50 index", inr(nifty_final), pct((nifty_final / capital - 1) * 100))
    if use_filter:
        pm = plain["metrics"]
        cols[3].metric("Bot without crash guard", inr(pm["final_value"]), pct(pm["total_return_pct"]))

    k = st.columns(5)
    k[0].metric("CAGR", pct(m["cagr_pct"]) if not np.isnan(m["cagr_pct"]) else "< 1 year")
    k[1].metric("Max drawdown", pct(m["max_drawdown_pct"]),
                f"B&H {pct(float((bh / bh.cummax() - 1).min() * 100))}", delta_color="off")
    k[2].metric("Closed trades", m["trades"])
    k[3].metric("Win rate", "—" if np.isnan(m["win_rate_pct"]) else f"{m['win_rate_pct']:.0f}%")
    k[4].metric("Time invested", f"{m['exposure_pct']:.0f}%")

    eq = go.Figure()
    eq.add_trace(go.Scatter(x=daily.index, y=daily["value"], name="Bot" + (" + crash guard" if use_filter else ""),
                            line=dict(color=GREEN, width=2.5)))
    if use_filter:
        eq.add_trace(go.Scatter(x=plain["daily"].index, y=plain["daily"]["value"], name="Bot, no guard",
                                line=dict(color=GREEN, width=1.5, dash="dot")))
    eq.add_trace(go.Scatter(x=bh.index, y=bh.values, name="Buy & hold", line=dict(color=GREY, width=1.5)))
    eq.add_trace(go.Scatter(x=nifty_curve.index, y=nifty_curve.values, name="NIFTY 50",
                            line=dict(color=BLUE, width=1.5)))
    eq.add_hline(y=capital, line_dash="dash", line_color="gray")
    eq.update_layout(height=380, hovermode="x unified", yaxis_title="Value (₹)",
                     legend=dict(orientation="h", y=1.1), margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(eq, width="stretch", key=f"equity_{bot_key}_{ticker}")

    dd = go.Figure()
    dd.add_trace(go.Scatter(x=daily.index, y=(daily["value"] / daily["value"].cummax() - 1) * 100,
                            name="Bot", fill="tozeroy", line=dict(color=GREEN)))
    dd.add_trace(go.Scatter(x=bh.index, y=(bh / bh.cummax() - 1) * 100, name="Buy & hold",
                            line=dict(color=GREY)))
    dd.update_layout(height=220, yaxis_title="Drawdown %", hovermode="x unified",
                     legend=dict(orientation="h", y=1.15), margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(dd, width="stretch", key=f"dd_{bot_key}_{ticker}")

    check = "✅ reconciles" if result["reconciles"] else "❌ does not reconcile"
    st.info(f"**The books:** capital {inr(capital)} + realised P&L {inr(result['realised_pnl'])} "
            f"({m['trades']} closed trades) + unrealised P&L {inr(result['unrealised_pnl'])} (open position) "
            f"= {inr(result['final_value'])} — {check}. Whole shares only; "
            f"{TRANSACTION_COST:.1%} cost on every buy and sell; fills at the next day's open.")

    st.markdown(f"#### If you had put {inr(capital)} into one of the bot's BUY signals")
    outcomes = signal_outcomes(result, df, capital)
    if outcomes.empty:
        st.caption("The bot made no buys in this period.")
    else:
        latest = outcomes.iloc[-1]
        choice = st.selectbox("BUY signal", outcomes.index[::-1],
                              format_func=lambda i: f"{outcomes.loc[i, 'Buy date']:%d %b %Y} @ "
                                                    f"{inr(outcomes.loc[i, 'Buy price'], 2)}"
                                                    + ("  (open)" if outcomes.loc[i, 'Status'] == 'Open' else ""))
        o = outcomes.loc[choice]
        if o["Status"] == "Closed":
            bot_line = (f"→ **{inr(o['Following bot'])}** when the bot sold on {o['Sell date']:%d %b %Y} "
                        f"@ {inr(o['Sell price'], 2)} (**{pct(o['Bot return %'])}**).")
        else:
            bot_line = (f"→ **{inr(o['Following bot'])}** if sold at today's close — the bot is still holding "
                        f"(**{pct(o['Bot return %'])}**).")
        st.success(f"{inr(capital)} at the BUY on {o['Buy date']:%d %b %Y} = {o['Shares']} shares "
                   f"@ {inr(o['Buy price'], 2)} {bot_line}  \n"
                   f"Ignoring the bot's sell and holding to today instead: **{inr(o['Held to today'])}** "
                   f"({pct(o['Hold return %'])}).")
        show = outcomes.copy()
        for c in ["Buy date", "Sell date"]:
            show[c] = show[c].apply(lambda d: "" if pd.isna(d) else f"{pd.Timestamp(d):%d %b %Y}")
        for c in ["Buy price", "Sell price"]:
            show[c] = show[c].apply(lambda v: "" if v is None or pd.isna(v) else inr(v, 2))
        for c in ["Following bot", "Held to today"]:
            show[c] = show[c].apply(inr)
        for c in ["Bot return %", "Hold return %"]:
            show[c] = show[c].apply(pct)
        st.dataframe(show.iloc[::-1], width="stretch", hide_index=True)

    if len(trades):
        with st.expander(f"Trade log ({len(trades)} closed trades, {inr(capital)} account)"):
            t = trades.copy()
            t["Result"] = np.where(t["pnl"] > 0, "✅ Win", "❌ Loss")
            t = t.rename(columns={"entry_date": "Entry", "entry_price": "Entry price", "exit_date": "Exit",
                                  "exit_price": "Exit price", "shares": "Shares", "invested": "Invested",
                                  "proceeds": "Proceeds", "pnl": "P&L", "return_pct": "Return %",
                                  "days_held": "Days"})
            for c in ["Entry", "Exit"]:
                t[c] = t[c].dt.strftime("%d %b %Y")
            for c in ["Entry price", "Exit price"]:
                t[c] = t[c].apply(lambda v: inr(v, 2))
            for c in ["Invested", "Proceeds", "P&L"]:
                t[c] = t[c].apply(inr)
            t["Return %"] = t["Return %"].apply(pct)
            st.dataframe(t.iloc[::-1], width="stretch", hide_index=True)

# ============================================================
# Tab 3 — market regime
# ============================================================
with tab_regime:
    r_icon, r_color, r_label = REGIME_STYLE[regime["state"]]
    st.markdown(f"#### {r_icon} Market regime: <span style='color:{r_color}'>{r_label}</span> "
                f"— risk score {regime['score']} / 10", unsafe_allow_html=True)
    st.caption("Score ≥ 5 → RISK-OFF (no new buys, exit positions); it stays on until the score drops below 4. "
               "3–4 → CAUTION (buys flagged). Breadth uses this bot's stock universe.")
    st.dataframe(regime["components"], width="stretch", hide_index=True)

    h = history[history.index >= max(start, history.index[-1] - pd.DateOffset(years=5))]
    rf = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
    rf.add_trace(go.Scatter(x=h.index, y=market["nifty"].reindex(h.index), name="NIFTY 50",
                            line=dict(color=BLUE)), row=1, col=1)
    rf.add_trace(go.Scatter(x=h.index, y=market["nifty_ma200"].reindex(h.index), name="200-DMA",
                            line=dict(color=PURPLE, width=1)), row=1, col=1)
    state = h["state"]
    seg_id = (state != state.shift()).cumsum()
    for _, seg in h.groupby(seg_id):
        s = seg["state"].iloc[0]
        if s != RISK_ON:
            rf.add_vrect(x0=seg.index[0], x1=seg.index[-1], line_width=0, opacity=0.15,
                         fillcolor=RED if s == RISK_OFF else AMBER, row=1, col=1)
    rf.add_trace(go.Scatter(x=h.index, y=h["score"], name="Risk score", fill="tozeroy",
                            line=dict(color=RED, width=1)), row=2, col=1)
    rf.add_hline(y=5, line_dash="dot", line_color=RED, row=2, col=1)
    rf.update_layout(height=480, hovermode="x unified", legend=dict(orientation="h", y=1.08),
                     margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(rf, width="stretch", key=f"regime_{bot_key}")
    st.caption("Red bands = RISK-OFF, amber = CAUTION. The guard can't make a stock crash-proof — it reduces "
               "exposure when crash-like conditions appear, at the cost of sometimes missing the rebound.")

# ============================================================
# Tab 4 — volume & factors
# ============================================================
with tab_factors:
    table, score, extra = analyze_factors(df, market)
    bull = int((table["Signal"] == BULLISH).sum())
    bear = int((table["Signal"] == BEARISH).sum())
    f1, f2, f3 = st.columns(3)
    f1.metric("Factor score", f"{score:+d}", f"{bull} bullish · {bear} bearish", delta_color="off")
    f2.metric("Beta to NIFTY", f"{extra['beta']:.2f}")
    f3.metric("Money flow (CMF 20d)", f"{extra['cmf']:+.2f}")

    def color_signal(v):
        return {BULLISH: f"color:{GREEN}; font-weight:600", BEARISH: f"color:{RED}; font-weight:600"}.get(v, "")

    st.dataframe(table.style.map(color_signal, subset=["Signal"]), width="stretch", hide_index=True)

    recent = df.iloc[-126:]
    ff = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.45, 0.3, 0.25], vertical_spacing=0.04,
                       subplot_titles=("Price", "On-balance volume", "Chaikin money flow (20d)"))
    ff.add_trace(go.Scatter(x=recent.index, y=recent["Close"], name="Close", line=dict(color=BLUE)), row=1, col=1)
    ff.add_trace(go.Scatter(x=recent.index, y=on_balance_volume(df).iloc[-126:], name="OBV",
                            line=dict(color=PURPLE)), row=2, col=1)
    cmf = chaikin_money_flow(df).iloc[-126:]
    ff.add_trace(go.Bar(x=cmf.index, y=cmf, name="CMF", marker_color=np.where(cmf >= 0, GREEN, RED)), row=3, col=1)
    ff.update_layout(height=520, showlegend=False, hovermode="x unified", margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(ff, width="stretch", key=f"factors_{ticker}")
    st.caption("Last 6 months. Rising OBV with rising price = volume confirms the move; "
               "CMF above zero = closes near the day's high on volume (buying pressure).")

# ============================================================
# Tab 5 — news sentiment
# ============================================================
SENT_ICON = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}


def news_card(title, news):
    st.markdown(f"#### {title}")
    if news["source"] == "claude":
        st.caption(f"Scored by Claude ({news['model']}) · fetched {news['fetched_at'].replace('T', ' ')}")
    else:
        st.caption("⚠️ Keyword fallback — not an LLM. It can't judge relevance or nuance, so it never changes "
                   "the final call.")
    if news.get("error"):
        st.warning(news["error"])
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=news["score"], number=dict(suffix=f"  {news['label']}"),
        gauge=dict(axis=dict(range=[-100, 100]), bar=dict(color=GREEN if news["score"] > 15 else
                                                          RED if news["score"] < -15 else GREY),
                   steps=[dict(range=[-100, -15], color="rgba(244,67,54,.15)"),
                          dict(range=[15, 100], color="rgba(0,200,83,.15)")])))
    gauge.update_layout(height=200, margin=dict(l=20, r=20, t=20, b=0))
    st.plotly_chart(gauge, width="stretch", key=f"gauge_{title}")
    st.markdown(f"**Confidence:** {news['confidence']}  \n{news['summary']}")
    if news["key_drivers"]:
        st.markdown("**Drivers:** " + " · ".join(news["key_drivers"]))
    if news["risks"]:
        st.markdown("**Risks:** " + " · ".join(news["risks"]))
    with st.expander(f"Headlines ({len(news['headlines'])})"):
        for h in news["headlines"]:
            scope = "" if news["source"] != "claude" else f" `{h['scope']}`"
            st.markdown(f"{SENT_ICON[h['sentiment']]} [{h['title']}]({h['link']}) — "
                        f"*{h['source']}, {h['published'][:10]}*{scope}")


with tab_news:
    if not use_news:
        st.info("News sentiment is switched off in the sidebar.")
    else:
        if not llm_available():
            st.info(f"Claude analysis is off because no API key is set. Create a file named `.env` in the "
                    f"project folder containing `ANTHROPIC_API_KEY=your-key` (from console.anthropic.com), then "
                    f"refresh. Model: `{SENTIMENT_MODEL}`.")
        n1, n2 = st.columns(2)
        with n1:
            news_card(f"{ticker.split('.')[0]} news", stock_news)
        with n2:
            news_card("Indian market news", market_news)

# ============================================================
# Tab 6 — out-of-sample report card
# ============================================================
with tab_report:
    st.markdown(f"#### {bot.name} — how it did on data it never trained on")
    ev = meta.get("evaluation")
    info = [f"**Trained:** {str(meta.get('trained_at', '?'))[:16].replace('T', ' ')}",
            f"**Timesteps:** {meta.get('total_timesteps', 0):,}",
            f"**Training data:** {meta.get('train_start', '?')} → {meta.get('train_end', '?')} "
            f"({len(meta.get('stocks_trained', []))} stocks)"]
    st.markdown(" · ".join(info))
    if meta.get("stocks_skipped"):
        st.caption("Skipped for missing/short data: " + ", ".join(meta["stocks_skipped"]))
    if not ev:
        st.info("No out-of-sample evaluation yet. Run `python evaluate.py --bot " + bot.key + "`.")
    else:
        b, g = ev["bot"], ev["bot_with_risk_filter"]
        st.markdown(f"Test period **{ev['test_start']} → {ev['test_end']}**, {b['stocks']} stocks, "
                    f"{inr(INITIAL_CAPITAL)} per stock.")
        card = pd.DataFrame([
            ["Buy & hold", b["bh_avg_return_pct"], b["bh_avg_max_dd_pct"], None],
            ["Bot", b["bot_avg_return_pct"], b["bot_avg_max_dd_pct"], b["bot_beats_bh_pct"]],
            ["Bot + crash guard", g["bot_avg_return_pct"], g["bot_avg_max_dd_pct"], g["bot_beats_bh_pct"]],
        ], columns=["Strategy", "Avg return", "Avg max drawdown", "Beats buy & hold on"])
        card["Avg return"] = card["Avg return"].apply(pct)
        card["Avg max drawdown"] = card["Avg max drawdown"].apply(pct)
        card["Beats buy & hold on"] = card["Beats buy & hold on"].apply(
            lambda v: "" if v is None or pd.isna(v) else f"{v:.0f}% of stocks")
        st.dataframe(card, width="stretch", hide_index=True)
        st.caption(f"Average closed trades per stock: {b['avg_trades']:.1f} · time invested: "
                   f"{b['avg_exposure_pct']:.0f}%.")
        eval_csv = bot.model_path + "_eval.csv"
        if os.path.exists(eval_csv):
            per = pd.read_csv(eval_csv).sort_values("bot_return_pct", ascending=False).rename(columns={
                "ticker": "Stock", "bot_return_pct": "Bot %", "bh_return_pct": "Buy & hold %",
                "bot_filtered_return_pct": "Bot + guard %", "bot_max_dd_pct": "Bot max DD %",
                "bh_max_dd_pct": "B&H max DD %", "bot_filtered_max_dd_pct": "Bot + guard max DD %",
                "trades": "Trades", "win_rate_pct": "Win rate %", "exposure_pct": "Invested %",
                "signal": "Signal now"})
            st.dataframe(per.round(1), width="stretch", hide_index=True)
    st.caption("A backtest over the training period always flatters the bot, which is why this card only uses the "
               "held-out period. No model can foresee news shocks; treat the bot as one input, not an oracle.")

st.divider()
st.caption("AI Trading System | Mohit Bhatt · Educational project, not investment advice. "
           "Backtests ignore slippage, taxes and liquidity limits; past results don't predict future returns.")
