# ============================================================
# verdict.py — Combine the bot, the market filter and the news into one call
#
#   1. Start from the PPO bot's position-aware signal (BUY / HOLD / SELL / WAIT)
#   2. Market RISK_OFF  → no new buys, open positions exited (the crash guard)
#   3. Strongly negative stock news (Claude, medium/high confidence)
#                       → no new buys; holders are told to review
#   4. Very negative market-wide news while the regime isn't RISK_ON
#                       → no new buys
# Keyword-fallback sentiment is shown on the dashboard but never changes the call.
# ============================================================

from market_regime import CAUTION, RISK_OFF, RISK_ON

STRONG_NEGATIVE = -40
STRONG_POSITIVE = 40


def _usable(news):
    return bool(news) and news.get("source") == "claude" and news.get("confidence") != "low"


def final_verdict(live, regime_state=None, stock_news=None, market_news=None):
    bot_signal = live["signal"]
    probs = live.get("probabilities") or {}
    signal = bot_signal
    reasons = []

    if bot_signal == "BUY":
        reasons.append(f"Bot is in cash and chose BUY ({probs.get('BUY', 0):.0%} policy probability).")
    elif bot_signal == "HOLD":
        reasons.append("Bot holds a position and chose to keep it.")
    elif bot_signal == "SELL":
        reasons.append(f"Bot holds a position and chose SELL ({probs.get('SELL', 0):.0%} policy probability).")
    else:
        reasons.append("Bot is in cash and chose not to buy.")

    if regime_state == RISK_OFF:
        if signal == "BUY":
            signal = "WAIT"
            reasons.append("Market is RISK-OFF: the crash guard blocks new buys.")
        elif signal == "HOLD":
            signal = "SELL"
            reasons.append("Market is RISK-OFF: the crash guard exits open positions.")
        elif signal == "SELL":
            reasons.append("Market is RISK-OFF, which supports the exit.")
        else:
            reasons.append("Market is RISK-OFF: the crash guard would block new buys anyway.")
    elif regime_state == CAUTION and signal == "BUY":
        reasons.append("Market is in CAUTION: consider a smaller position than usual.")

    if _usable(stock_news):
        score = stock_news["score"]
        if score <= STRONG_NEGATIVE and signal == "BUY":
            signal = "WAIT"
            reasons.append(f"Stock news is strongly negative ({score:+d}): wait for it to clear.")
        elif score <= STRONG_NEGATIVE and signal == "HOLD":
            reasons.append(f"Stock news is strongly negative ({score:+d}): review the position.")
        elif score >= STRONG_POSITIVE and signal in ("BUY", "HOLD"):
            reasons.append(f"Stock news is positive ({score:+d}) and supports the call.")

    if _usable(market_news) and market_news["score"] <= -50 and signal == "BUY" and regime_state != RISK_ON:
        signal = "WAIT"
        reasons.append(f"Market-wide news is very negative ({market_news['score']:+d}) while the market is under stress.")

    # Conviction: how many independent checks point the same way as the call
    bullish = signal in ("BUY", "HOLD")
    votes = []
    if regime_state is not None:
        votes.append(0 if regime_state == CAUTION else 1 if (regime_state == RISK_ON) == bullish else -1)
    for news in (stock_news, market_news):
        if _usable(news) and abs(news["score"]) >= 15:
            votes.append(1 if (news["score"] > 0) == bullish else -1)
    if any(v < 0 for v in votes):
        conviction = "Low"
    elif sum(votes) >= 2:
        conviction = "High"
    else:
        conviction = "Medium"

    return {"signal": signal, "bot_signal": bot_signal, "reasons": reasons, "conviction": conviction}
