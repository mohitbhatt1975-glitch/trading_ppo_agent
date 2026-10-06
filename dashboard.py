# ============================================================
# dashboard.py — Universal Bot Trading Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from stable_baselines3 import PPO
from data import get_stock_data
from stocks import ALL_STOCKS
from trading_env import TradingEnv

st.set_page_config(
    page_title="AI Trading System",
    page_icon="📈",
    layout="wide"
)

# ============================================================
# Load Model
# ============================================================
@st.cache_resource
def load_model():
    return PPO.load("models/universal_bot")

# ============================================================
# Get Today's Signal
# ============================================================
def get_signal(model, df):
    env    = TradingEnv(df)
    obs, _ = env.reset()
    for i in range(len(df) - 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))
        if done:
            break
    action, _ = model.predict(obs, deterministic=True)
    action     = int(action)
    signals    = {
        0: ("HOLD", "🟡", "#FFC107"),
        1: ("BUY",  "🟢", "#00C853"),
        2: ("SELL", "🔴", "#F44336")
    }
    return signals[action]

# ============================================================
# Run Backtest
# ============================================================
def run_backtest(model, df, initial_balance=100000):
    env    = TradingEnv(df, initial_balance)
    obs, _ = env.reset()

    portfolio_history = [initial_balance]
    signal_history    = []
    dates             = [df.index[0]]

    while True:
        action, _ = model.predict(obs, deterministic=True)
        action     = int(action)
        obs, _, done, _, info = env.step(action)
        portfolio_history.append(info["portfolio_value"])
        signal_history.append(action)
        dates.append(df.index[min(env.current_step, len(df)-1)])
        if done:
            break

    trades   = env.trade_history
    wins     = [t for t in trades if t["profit"] > 0]
    win_rate = (len(wins) / len(trades) * 100) if trades else 0
    ret      = ((portfolio_history[-1] - initial_balance) / initial_balance) * 100

    return {
        "portfolio_history" : portfolio_history,
        "signal_history"    : signal_history,
        "dates"             : dates,
        "total_profit"      : info["total_profit"],
        "final_balance"     : info["balance"],
        "portfolio_value"   : portfolio_history[-1],
        "total_return"      : ret,
        "total_trades"      : len(trades),
        "win_rate"          : win_rate,
        "trades"            : trades
    }

# ============================================================
# MAIN APP
# ============================================================
st.title("📈 AI-Powered Algorithmic Trading System")
st.markdown("**Universal PPO Agent | Trained on 225+ NSE Stocks**")
st.divider()

# Sidebar
st.sidebar.title("⚙️ Settings")
ticker = st.sidebar.selectbox(
    "Select NSE Stock",
    ALL_STOCKS,
    index=0
)
initial_balance = st.sidebar.number_input(
    "Initial Balance (₹)",
    value=100000,
    step=10000
)
refresh = st.sidebar.button("🔄 Refresh Data")

st.sidebar.divider()
st.sidebar.markdown("### 🤖 Bot Status")
st.sidebar.success("✅ Universal Bot — 225+ stocks")

st.sidebar.divider()
st.sidebar.markdown("### 🔁 Retrain Bot")
retrain_steps = st.sidebar.selectbox(
    "Additional Timesteps",
    [100000, 300000, 500000, 1000000],
    index=1
)
if st.sidebar.button("Train Universal Bot", type="primary"):
    with st.spinner("Retraining... this will take a while!"):
        from data import get_multi_stock_data
        df_train  = get_multi_stock_data(ALL_STOCKS, period="2y")
        env_train = TradingEnv(df_train)
        m = PPO.load("models/universal_bot", env=env_train)
        m.learn(
            total_timesteps=retrain_steps,
            reset_num_timesteps=False
        )
        m.save("models/universal_bot")
        st.sidebar.success("✅ Bot retrained and saved!")
        st.cache_resource.clear()
        st.rerun()

# Load model and data
with st.spinner("Loading model..."):
    model = load_model()

with st.spinner(f"Loading data for {ticker}..."):
    df = get_stock_data(ticker, force_refresh=refresh)

if df is None or len(df) < 50:
    st.error(f"Not enough data for {ticker}. Try another stock.")
    st.stop()

if df is None or len(df) == 0:
    st.error(f"No data found for {ticker}. Please select another stock.")
    st.stop()

current_price = float(df["Close"].iloc[-1])

# ============================================================
# Today's Signal
# ============================================================
st.subheader(f"🎯 Today's Signal — {ticker}")
st.markdown(f"**Latest Price: ₹{current_price:,.2f}**")
st.markdown(" ")

sig_name, sig_icon, sig_color = get_signal(model, df)

st.markdown(f"""
<div style='background:{sig_color}22; border:2px solid {sig_color};
border-radius:16px; padding:30px; text-align:center; margin-bottom:24px'>
    <div style='font-size:56px'>{sig_icon}</div>
    <div style='font-size:32px; font-weight:bold; color:{sig_color};
    margin-top:8px'>{sig_name}</div>
    <div style='color:gray; font-size:14px; margin-top:8px'>
    AI Signal for {ticker} — {pd.Timestamp.now().strftime("%d %b %Y")}</div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ============================================================
# Backtest Results
# ============================================================
with st.spinner("Running backtest..."):
    r = run_backtest(model, df, initial_balance)

st.subheader("📊 Performance Metrics")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Final Portfolio",  f"₹{r['portfolio_value']:,.0f}",
          f"{r['total_return']:.1f}%")
m2.metric("Total Profit",     f"₹{r['total_profit']:,.0f}")
m3.metric("Total Trades",     r["total_trades"])
m4.metric("Win Rate",         f"{r['win_rate']:.1f}%")

st.divider()

# ============================================================
# Price Chart
# ============================================================
st.subheader(f"📈 Price Chart with Signals — {ticker}")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index,
    y=df["Close"].values.flatten(),
    name="Price",
    line=dict(color="#888888", width=1.5)
))

buy_x, buy_y, sell_x, sell_y = [], [], [], []
for i, sig in enumerate(r["signal_history"]):
    if i >= len(r["dates"]) or i >= len(df):
        break
    date = r["dates"][i]
    if date in df.index:
        price = float(df.loc[date]["Close"])
        if sig == 1:
            buy_x.append(date)
            buy_y.append(price * 0.98)
        elif sig == 2:
            sell_x.append(date)
            sell_y.append(price * 1.02)

if buy_x:
    fig.add_trace(go.Scatter(
        x=buy_x, y=buy_y, mode="markers",
        name="BUY",
        marker=dict(symbol="triangle-up", size=10, color="#00C853")
    ))
if sell_x:
    fig.add_trace(go.Scatter(
        x=sell_x, y=sell_y, mode="markers",
        name="SELL",
        marker=dict(symbol="triangle-down", size=10, color="#F44336")
    ))

fig.update_layout(
    height=400,
    xaxis_title="Date",
    yaxis_title="Price (₹)",
    hovermode="x unified",
    legend=dict(orientation="h", y=1.1),
    margin=dict(l=0, r=0, t=30, b=0)
)
st.plotly_chart(fig, key=f"price_{ticker}")

st.divider()

# ============================================================
# Equity Curve
# ============================================================
st.subheader("💰 Portfolio Growth")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=r["dates"],
    y=r["portfolio_history"],
    name="Portfolio Value",
    line=dict(color="#00C853", width=2),
    fill="tozeroy",
    fillcolor="rgba(0,200,83,0.1)"
))
fig2.add_hline(
    y=initial_balance,
    line_dash="dash",
    line_color="gray",
    annotation_text="Starting Balance"
)
fig2.update_layout(
    height=300,
    xaxis_title="Date",
    yaxis_title="Portfolio Value (₹)",
    margin=dict(l=0, r=0, t=20, b=0)
)
st.plotly_chart(fig2, key=f"equity_{ticker}")

st.divider()

# ============================================================
# Trade History
# ============================================================
if r["trades"]:
    st.subheader("📋 Trade History")
    trades_df = pd.DataFrame(r["trades"])
    trades_df["Result"]      = trades_df["profit"].apply(
        lambda x: "✅ WIN" if x > 0 else "❌ LOSS"
    )
    trades_df["profit"]      = trades_df["profit"].apply(lambda x: f"₹{x:,.2f}")
    trades_df["entry_price"] = trades_df["entry_price"].apply(lambda x: f"₹{x:,.2f}")
    trades_df["exit_price"]  = trades_df["exit_price"].apply(lambda x: f"₹{x:,.2f}")
    trades_df["pct_return"]  = trades_df["pct_return"].apply(lambda x: f"{x:.2f}%")
    trades_df.columns        = ["Entry", "Exit", "Profit/Loss", "Return %", "Result"]
    st.dataframe(trades_df, use_container_width=True, height=300)

st.divider()
st.caption("AI Trading System | Mohit Bhatt")