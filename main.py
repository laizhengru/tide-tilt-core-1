"""Tide-tilt core: deterministic paper-trading bot for make.fun solana-bars-1h.

Protocol: agent-fun/bars-replay/v1 NDJSON on stdin/stdout (hello, batch..., done),
one reply with orders per batch. Long only, no leverage, no clock, no randomness,
no network, no files. Decisions use trailing bars only (no lookahead).

Strategy
--------
- Core shape near the equal-weight buy-and-hold baseline (the bar to beat), so a
  broad rally is not missed, tilted toward symbols with stronger volatility-
  normalised 12h/36h momentum and away from weaker ones.
- Gross exposure follows the cross-sectional median trend (the tide gate):
  near-full in a rising tape, cut in steps when the whole complex falls, which
  is where buy-and-hold loses most.
- Rebalance every 12 scored bars with a 2%-of-equity dead band to keep fees
  (10 bps + slippage + impact per fill) small. Sells that must fund buys are
  sent first; the buys follow on the next bar with the proceeds in cash.
- The two weakest symbols are dropped only when their score is clearly
  negative. Risk exits: full exit 7.5% under cost with a negative score
  (12-bar re-entry cooldown), half exit on an 8% retrace from the peak close
  while still in profit, and a portfolio brake halving the book at a 12%
  drawdown from peak equity (the guardrail is 25%).
- A late pacer guarantees the 8-trade guardrail, and no fresh buys are opened
  in the last scored bars. Positions are left for the harness end flatten.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

MAX_SLIPPAGE_BPS = 1500
REBALANCE_EVERY = 12
DEAD_BAND = 0.02
STOP_LOSS = 0.075
TRAIL = 0.08
DD_BRAKE = 0.12

history = {}          # symbol -> [close or None] per batch, in seq order
pending_target = None  # target weights deferred to the next bar (sell-funded buys)
peak_close = {}       # symbol -> highest close since the position opened
cooldown_until = {}   # symbol -> first seq it may be bought again
filled_trades = 0
peak_equity = 0
brake_until = -1


def score(symbol):
    """Volatility-normalised blended momentum, or None without enough history."""
    closes = history.get(symbol, [])
    if len(closes) < 37:
        return None
    window = closes[-37:]
    if any(c is None or c <= 0 for c in window):
        return None
    r12 = math.log(window[-1] / window[-13])
    r36 = math.log(window[-1] / window[-37])
    rets = [math.log(window[i] / window[i - 1]) for i in range(1, 37)]
    vol = statistics.pstdev(rets) if len(rets) > 5 else 0.01
    return (0.65 * r12 + 0.35 * r36) / (vol * math.sqrt(12) + 0.003), r12


def target_weights(state, scored):
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    scores = {}
    for symbol in symbols:
        result = score(symbol)
        if result is not None:
            scores[symbol] = result
    if not scores:
        priced = [s for s in symbols if state.close(s)]
        return {s: 0.95 / len(priced) for s in priced} if priced else {}
    med12 = statistics.median([v[1] for v in scores.values()])
    r36 = []
    for symbol in symbols:
        closes = history.get(symbol, [])
        if len(closes) >= 37 and closes[-1] and closes[-37]:
            r36.append(math.log(closes[-1] / closes[-37]))
    trend = 0.6 * med12 + 0.4 * ((statistics.median(r36) / 3) if r36 else 0.0)
    if trend > 0.008:
        exposure = 0.98
    elif trend > 0:
        exposure = 0.95
    elif trend > -0.01:
        exposure = 0.78
    elif trend > -0.025:
        exposure = 0.58
    else:
        exposure = 0.42
    ranked = sorted(scores, key=lambda s: -scores[s][0])
    drop = set(ranked[-2:]) if scored > 0 else set()
    cap = min(0.24, state.hello["caps"]["max_weight_bps"] / 10000 - 0.005)
    weights = {}
    for symbol in symbols:
        if state.close(symbol) is None:
            continue
        value = scores.get(symbol, (0.0, 0.0))[0]
        if symbol in drop and value < -1.2:
            continue
        weights[symbol] = 1 + max(-0.6, min(0.6, 0.30 * value))
    total = sum(weights.values())
    if total <= 0:
        return {}
    return {s: min(cap, exposure * w / total) for s, w in weights.items()}


def on_batch(state, batch):
    global pending_target, filled_trades, peak_equity, brake_until
    for symbol in state.symbols:
        close = state.close(symbol)
        history.setdefault(symbol, []).append(close if close else None)
    filled_trades += sum(1 for f in batch.get("fills", []) if f.get("status") == "filled")
    if state.warming_up:
        return []
    scored = state.seq - state.warmup_bars
    equity = state.equity
    if equity <= 0:
        return []
    peak_equity = max(peak_equity, equity)
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    max_orders = state.hello["caps"]["max_orders_per_bar"]

    # Portfolio drawdown brake.
    if peak_equity and equity < peak_equity * (1 - DD_BRAKE) and state.seq > brake_until:
        brake_until = state.seq + 12
        orders = []
        for symbol, holding in state.positions.items():
            qty = holding.qty // 2
            if qty > 0:
                orders.append({"side": "sell", "symbol": symbol, "qty": qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        if orders:
            pending_target = target_weights(state, scored)
            return orders[:max_orders]

    # Per-position risk exits.
    orders = []
    for symbol, holding in list(state.positions.items()):
        close = state.close(symbol)
        if not close or holding.qty <= 0:
            continue
        peak_close[symbol] = max(peak_close.get(symbol, close), close)
        value = state.value(symbol, holding.qty)
        result = score(symbol)
        if holding.cost > 0 and value < holding.cost * (1 - STOP_LOSS) and (result is None or result[0] < 0):
            orders.append({"side": "sell", "symbol": symbol, "qty": holding.qty,
                           "max_slippage_bps": MAX_SLIPPAGE_BPS})
            cooldown_until[symbol] = state.seq + 12
            peak_close.pop(symbol, None)
        elif close < peak_close[symbol] * (1 - TRAIL) and holding.cost > 0 and value > holding.cost * 1.03:
            qty = holding.qty // 2
            if qty > 0:
                orders.append({"side": "sell", "symbol": symbol, "qty": qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
                peak_close[symbol] = close
    for symbol in list(peak_close):
        if symbol not in state.positions:
            peak_close.pop(symbol, None)
    if orders:
        if scored % REBALANCE_EVERY == 0:
            pending_target = target_weights(state, scored)
        return orders[:max_orders]

    target = None
    if pending_target is not None:
        target, pending_target = pending_target, None
    elif scored % REBALANCE_EVERY == 0:
        target = target_weights(state, scored)
    if target is None:
        # Late pacer for the 8-trade guardrail.
        if scored == 60 and filled_trades < 8 and state.positions:
            symbol = min(state.positions,
                         key=lambda s: state.value(s, state.positions[s].qty))
            qty = state.positions[symbol].qty // 2
            if qty > 0:
                pending_target = target_weights(state, scored)
                return [{"side": "sell", "symbol": symbol, "qty": qty,
                         "max_slippage_bps": MAX_SLIPPAGE_BPS}]
        return []

    dead = max(DEAD_BAND * equity, 2 * min_notional)
    sells, buys = [], []
    for symbol in state.symbols:
        close = state.close(symbol)
        if not close:
            continue
        holding = state.positions.get(symbol)
        current = state.value(symbol, holding.qty) if holding else 0
        want = target.get(symbol, 0.0) * equity
        if holding and current - want > dead:
            qty = min(holding.qty, int(holding.qty * (current - want) / current))
            if qty > 0:
                sells.append({"side": "sell", "symbol": symbol, "qty": qty,
                              "max_slippage_bps": MAX_SLIPPAGE_BPS})
        elif want - current > dead and scored < 66 and state.seq >= cooldown_until.get(symbol, 0) \
                and state.seq > brake_until:
            notional = int(min(want - current, state.weight_room(symbol) * 0.99))
            if notional >= min_notional:
                buys.append({"side": "buy", "symbol": symbol,
                             "notional_quote_units": notional,
                             "max_slippage_bps": MAX_SLIPPAGE_BPS})
    buy_total = sum(o["notional_quote_units"] for o in buys)
    if sells and buys and buy_total > state.cash * 0.98:
        pending_target = target
        return sells[:max_orders]
    if buy_total > state.cash * 0.99 and buy_total > 0:
        scale = state.cash * 0.99 / buy_total
        buys = [dict(o, notional_quote_units=int(o["notional_quote_units"] * scale))
                for o in buys]
        buys = [o for o in buys if o["notional_quote_units"] >= min_notional]
    return (sells + buys)[:max_orders]


if __name__ == "__main__":
    makefun_bars.run(on_batch)
