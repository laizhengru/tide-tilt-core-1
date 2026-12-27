"""Local protocol tests: synthetic bars only, no network, no real funds."""
import json
import math
import subprocess
import sys

SYMBOLS = ["FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH", "WIF"]


def hello(warmup=64):
    msg = {
        "type": "hello", "protocol": "agent-fun/bars-replay/v1", "seed": "1",
        "symbols": [{"symbol": s, "mint": "1" * 32, "price_scale": 10, "qty_scale": 6}
                    for s in SYMBOLS],
        "capital": {"quote": "USDC", "quote_scale": 6, "quote_units": "10000000000"},
        "bar_interval": "1h", "first_close_ms": 0,
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500, "shorts": False, "leverage": False},
        "fees": {"fee_bps": 10, "slippage_bps": 5, "min_notional_quote_units": "1000000"},
        "latency_bars": 1,
    }
    if warmup:
        msg["warmup_bars"] = warmup
    return msg


def batch(seq, drift=0.001, positions=None, empty=False, zero=False):
    bars = []
    if not empty:
        for i, s in enumerate(SYMBOLS):
            price = int(1_000_000_000 * (1 + 0.2 * i) * math.exp(drift * (1 + 0.1 * i) * seq))
            if zero and s == "SOL":
                price = 0
            bars.append({"symbol": s, "t": seq * 3600000, "o": str(price), "h": str(price),
                         "l": str(price), "c": str(price), "v": None,
                         "o_depth": ["3000000000000"], "c_depth": ["3000000000000"]})
    return {"type": "batch", "seq": seq, "t": seq * 3600000, "bars": bars, "fills": [],
            "account": {"cash_quote_units": "10000000000", "positions": positions or [],
                        "equity_quote_units": "10000000000"}}


def run_bot(lines):
    proc = subprocess.run([sys.executable, "-P", "-s", "main.py"], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.strip().splitlines()]


def scenario(drift=0.001, n=136, warmup=64, **kw):
    lines = [json.dumps(hello(warmup))]
    lines += [json.dumps(batch(seq, drift=drift, **kw)) for seq in range(n)]
    lines.append(json.dumps({"type": "done", "seq": n, "reason": "end_of_data",
                              "account": {"cash_quote_units": "10000000000", "positions": [],
                                          "equity_quote_units": "10000000000"}}))
    return lines


def test_warmup_and_first_trades():
    replies = run_bot(scenario())
    assert len(replies) == 136
    assert all(r["orders"] == [] for r in replies[:64]), "no orders during warmup"
    assert replies[64]["orders"], "first scored bar should deploy the core"
    assert all(o["side"] == "buy" for o in replies[64]["orders"])
    total = sum(int(o["notional_quote_units"]) for o in replies[64]["orders"])
    assert total <= 10_000_000_000, "buys must fit in cash"


def test_determinism():
    lines = scenario(drift=-0.002)
    assert run_bot(lines) == run_bot(lines)


def test_empty_and_zero_bars():
    replies = run_bot(scenario(n=70, empty=True))
    assert len(replies) == 70 and all(r["orders"] == [] for r in replies)
    replies = run_bot(scenario(n=70, zero=True))
    assert len(replies) == 70  # zero close must not crash the bot


def test_existing_position_stop():
    # Falling tape, an existing SOL position far under cost: expect a sell.
    positions = [{"symbol": "SOL", "qty": "1000000", "cost_quote_units": "2000000000"}]
    lines = [json.dumps(hello(40))]
    lines += [json.dumps(batch(seq, drift=-0.01,
                                positions=positions if seq >= 40 else []))
              for seq in range(45)]
    lines.append(json.dumps({"type": "done", "seq": 45, "reason": "end_of_data",
                              "account": {"cash_quote_units": "8000000000",
                                          "positions": positions,
                                          "equity_quote_units": "9000000000"}}))
    replies = run_bot(lines)
    sells = [o for r in replies[40:] for o in r["orders"] if o["side"] == "sell"]
    assert sells, "underwater position in a falling tape should be exited"


if __name__ == "__main__":
    test_warmup_and_first_trades()
    test_determinism()
    test_empty_and_zero_bars()
    test_existing_position_stop()
    print("all tests passed")
