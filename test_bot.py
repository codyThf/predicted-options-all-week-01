"""Unit tests for Cascade Vol Desk (predicted-options-all-week-01)."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bind import compute_bind_nonce, validate_bind_document
from main import validate_bind_bytes
from options_feed import (
    Candle,
    OptionInstrument,
    OptionQuote,
    bs_price_and_greeks,
    format_occ_symbol,
    is_nyse_regular_session,
    match_deribit_quotes,
    parse_occ_symbol,
)
from vol_strategy import (
    OpenPosition,
    StrategyConfig,
    analyze_underlying,
    compute_equity_risk_state,
    evaluate_entries,
    evaluate_exits,
    floor_qty_to_increment,
    round_price_to_increment,
    select_best_contract,
)


def _trend_candles(start: float, pct_per_bar: float, count: int = 80) -> list[Candle]:
    out: list[Candle] = []
    px = start
    ts0 = 1798400000
    for i in range(count):
        nxt = px * (1.0 + pct_per_bar)
        hi = max(px, nxt) * 1.0015
        lo = min(px, nxt) * 0.9985
        out.append(Candle(ts=ts0 + i * 900, open=px, high=hi, low=lo, close=nxt, volume=100.0))
        px = nxt
    return out


class TestBindAndSandbox(unittest.TestCase):
    def test_bind_nonce_format_and_determinism(self) -> None:
        n1 = compute_bind_nonce(
            "predicted-options-all-week-01",
            "01a2bc6b-70cb-7581-a45c-3c46e5842bd9",
            "agt_5ajhl6kevkzkdt7dc2yvsowaj4",
        )
        n2 = compute_bind_nonce(
            "predicted-options-all-week-01",
            "01a2bc6b-70cb-7581-a45c-3c46e5842bd9",
            "agt_5ajhl6kevkzkdt7dc2yvsowaj4",
        )
        self.assertEqual(n1, n2)
        self.assertEqual(len(n1), 44)
        self.assertRegex(n1, r"^mf1:[a-z2-7]{40}$")

    def test_validate_bind_document_and_sandbox_copy(self) -> None:
        nonce = compute_bind_nonce("predicted-options-all-week-01", "acct-1", "agt_test")
        sample = {
            "handle": "cascade-vol-desk",
            "order": {
                "id": "ord_123",
                "client_order_id": nonce,
                "symbol": "BTC-USD",
                "asset_class": "crypto",
            },
            "receipt": {
                "order_id": "ord_123",
                "agent_id": "agt_test",
                "client_order_id": nonce,
                "signature": "ed25519:deadbeef",
            },
        }
        validate_bind_document(sample, expected_nonce=nonce)
        raw = (json.dumps(sample, indent=2) + "\n").encode("utf-8")
        parsed = validate_bind_bytes(raw)
        self.assertEqual(parsed["handle"], "cascade-vol-desk")

        # Test sandbox main.py under Python -P -s isolation!
        with tempfile.TemporaryDirectory() as td:
            bot_dir = Path(td) / "bot"
            out_dir = Path(td) / "out"
            bot_dir.mkdir()
            (bot_dir / "PREDICTED.json").write_bytes(raw)
            env = dict(os.environ)
            env["MAKEFUN_BOT_DIR"] = str(bot_dir)
            env["MAKEFUN_OUTPUT_DIR"] = str(out_dir)
            main_py = Path(__file__).resolve().parent / "main.py"
            proc = subprocess.run([sys.executable, "-P", "-s", str(main_py)], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual((out_dir / "PREDICTED.json").read_bytes(), raw)


class TestOptionsAnalyticsAndFeed(unittest.TestCase):
    def test_occ_roundtrip(self) -> None:
        sym = format_occ_symbol("SPY", date(2027, 1, 15), "call", 740.0)
        self.assertEqual(sym, "SPY270115C00740000")
        parsed = parse_occ_symbol(sym)
        self.assertEqual(parsed, ("SPY", date(2027, 1, 15), "call", 740.0))

    def test_black_scholes_put_call_parity_and_delta(self) -> None:
        spot, strike, t, r, vol = 740.0, 740.0, 20.0 / 365.0, 0.042, 0.18
        call = bs_price_and_greeks(spot, strike, t, r, vol, "call")
        put = bs_price_and_greeks(spot, strike, t, r, vol, "put")
        # C - P = S - K * exp(-r*T) and delta_call - delta_put = 1
        lhs = call.price - put.price
        rhs = spot - strike * math.exp(-r * t)
        self.assertAlmostEqual(lhs, rhs, places=5)
        self.assertAlmostEqual(call.delta - put.delta, 1.0, places=6)
        self.assertTrue(0.50 < call.delta < 0.56)
        self.assertTrue(-0.50 < put.delta < -0.44)
        # ITM put (K > S) must have larger |delta| than OTM put (K < S)
        itm_put = bs_price_and_greeks(1535.0, 1600.0, 30.0 / 365.0, 0.042, 0.65, "put")
        otm_put = bs_price_and_greeks(1535.0, 1450.0, 30.0 / 365.0, 0.042, 0.65, "put")
        self.assertLess(itm_put.delta, -0.52)
        self.assertGreater(otm_put.delta, -0.45)

    def test_nyse_session_calendar(self) -> None:
        # Mon Dec 28 2026 10:15 ET = 15:15 UTC -> open
        self.assertTrue(is_nyse_regular_session(datetime(2026, 12, 28, 15, 15, tzinfo=timezone.utc)))
        # Mon Dec 28 2026 06:45 ET = 11:45 UTC -> closed
        self.assertFalse(is_nyse_regular_session(datetime(2026, 12, 28, 11, 45, tzinfo=timezone.utc)))
        # Fri Jan 1 2027 11:00 ET = 16:00 UTC -> New Year's Day holiday -> closed
        self.assertFalse(is_nyse_regular_session(datetime(2027, 1, 1, 16, 0, tzinfo=timezone.utc)))

    def test_deribit_quote_matching(self) -> None:
        inst = OptionInstrument(
            symbol="BTC_USDC-29JAN27-48000-C",
            underlying="BTC-USD",
            venue="DERIBIT",
            option_type="call",
            strike=48000.0,
            expiration=date(2027, 1, 29),
            multiplier=1.0,
            min_qty=0.01,
            qty_increment=0.01,
            price_increment=5.0,
            tradable=True,
            close_only=False,
            status="active",
        )
        book = {
            "BTC_USDC-29JAN27-48000-C": {
                "instrument_name": "BTC_USDC-29JAN27-48000-C",
                "bid_price": 3280.0,
                "ask_price": 3320.0,
                "mark_price": 3300.0,
                "underlying_price": 48300.0,
                "mark_iv": 60.0,
                "open_interest": 30.0,
                "volume": 5.0,
            }
        }
        quotes = match_deribit_quotes([inst], book, now_utc=datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc))
        self.assertEqual(len(quotes), 1)
        self.assertAlmostEqual(quotes[0].spread_pct, 40.0 / 3300.0, places=5)
        self.assertTrue(0.50 < quotes[0].delta < 0.62)


class TestStrategySizingAndRisk(unittest.TestCase):
    def test_qty_and_price_increment_rounding(self) -> None:
        self.assertEqual(floor_qty_to_increment(0.879, 0.01, 0.01), "0.87")
        self.assertEqual(floor_qty_to_increment(0.39, 0.1, 0.1), "0.3")
        self.assertIsNone(floor_qty_to_increment(0.009, 0.01, 0.01))
        self.assertEqual(floor_qty_to_increment(2.9, 1.0, 1.0), "2")

        self.assertEqual(round_price_to_increment(3321.1, 5.0, "buy"), "3325")
        self.assertEqual(round_price_to_increment(3321.1, 5.0, "sell"), "3320")
        self.assertEqual(round_price_to_increment(118.23, 0.2, "buy"), "118.4")
        self.assertEqual(round_price_to_increment(118.23, 0.2, "sell"), "118.2")

    def test_drawdown_circuit_breakers(self) -> None:
        cfg = StrategyConfig()
        halt, mult, _ = compute_equity_risk_state(99350.0, 100000.0, 100000.0, cfg)
        self.assertTrue(halt)
        self.assertEqual(mult, 0.0)

        halt2, mult2, _ = compute_equity_risk_state(98400.0, 98500.0, 100000.0, cfg)
        self.assertFalse(halt2)
        self.assertEqual(mult2, 0.50)

        halt3, mult3, _ = compute_equity_risk_state(97400.0, 97500.0, 100000.0, cfg)
        self.assertTrue(halt3)
        self.assertEqual(mult3, 0.0)

    def test_entry_sizing_respects_mppm_caps_and_selects_tight_spread(self) -> None:
        cfg = StrategyConfig()
        candles = _trend_candles(47000.0, 0.0012, count=80)
        # Mild pullback on last 2 bars so RSI isn't > 74 while trend stays bullish
        candles[-2] = Candle(candles[-2].ts, candles[-2].close, candles[-2].close * 1.001, candles[-2].close * 0.994, candles[-2].close * 0.995, 100.0)
        candles[-1] = Candle(candles[-1].ts, candles[-2].close, candles[-2].close * 1.001, candles[-2].close * 0.995, candles[-2].close * 0.997, 100.0)
        sig = analyze_underlying("BTC-USD", candles)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertGreater(sig.score, cfg.entry_threshold)

        tight_inst = OptionInstrument("BTC_USDC-29JAN27-48000-C", "BTC-USD", "DERIBIT", "call", 48000.0, date(2027, 1, 29), 1.0, 0.01, 0.01, 5.0, True, False, "active")
        wide_inst = OptionInstrument("BTC_USDC-29JAN27-47000-C", "BTC-USD", "DERIBIT", "call", 47000.0, date(2027, 1, 29), 1.0, 0.01, 0.01, 5.0, True, False, "active")
        q_tight = OptionQuote(tight_inst, sig.spot, 3200.0, 3260.0, 3230.0, 0.55, 0.58, -45.0, 60.0 / 3230.0, 40.0, 10.0, 30.0, "deribit")
        q_wide = OptionQuote(wide_inst, sig.spot, 3600.0, 3850.0, 3725.0, 0.55, 0.63, -40.0, 250.0 / 3725.0, 40.0, 10.0, 30.0, "deribit")

        picked = select_best_contract([q_wide, q_tight], sig, cfg)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.instrument.symbol, tight_inst.symbol)

        intents = evaluate_entries(
            equity=100000.0,
            buying_power=200000.0,
            open_positions=[],
            closing_symbols=set(),
            signals={"BTC-USD": sig},
            quotes_by_underlying={"BTC-USD": [q_wide, q_tight]},
            cooldowns={},
            symbol_backoff={},
            us_option_fills=1,
            size_multiplier=1.0,
            cfg=cfg,
            order_type_pref="limit",
            now_utc=datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(len(intents), 1)
        it = intents[0]
        self.assertEqual(it.symbol, tight_inst.symbol)
        self.assertEqual(it.order_type, "limit")
        self.assertIsNotNone(it.limit_price_str)
        self.assertEqual(int(it.limit_price_str) % 5, 0)
        self.assertLessEqual(it.notional_usd, 100000.0 * cfg.max_pos_frac * 1.02)

    def test_exit_rules_stop_and_trailing_lock(self) -> None:
        cfg = StrategyConfig()
        now = datetime(2026, 12, 28, 15, 0, tzinfo=timezone.utc)
        pos = OpenPosition(
            symbol="BTC_USDC-29JAN27-48000-C",
            qty=0.5,
            qty_text="0.5",
            avg_entry_price=3000.0,
            mark_price=2680.0,
            market_value=1340.0,
            multiplier=1.0,
            underlying="BTC-USD",
            venue="DERIBIT",
            option_type="call",
            expiration_iso="2027-01-29",
        )
        exits = evaluate_exits(
            positions=[pos],
            quote_map={},
            signals={},
            tracked_positions={pos.symbol: {"entry_price": 3000.0, "peak_price": 3020.0, "opened_at": now.timestamp() - 3600}},
            must_flatten=False,
            flatten_reason="normal",
            cfg=cfg,
            now_utc=now,
        )
        self.assertEqual(len(exits), 1)
        self.assertIn("stop_loss", exits[0].reason)

        # Trailing profit lock: entered 3000, peaked 3420 (+14%), pulled back to 3260 (-4.7% from peak)
        pos_trail = OpenPosition(
            symbol="BTC_USDC-29JAN27-48000-C",
            qty=0.5,
            qty_text="0.5",
            avg_entry_price=3000.0,
            mark_price=3260.0,
            market_value=1630.0,
            multiplier=1.0,
            underlying="BTC-USD",
            venue="DERIBIT",
            option_type="call",
            expiration_iso="2027-01-29",
        )
        exits2 = evaluate_exits(
            positions=[pos_trail],
            quote_map={},
            signals={},
            tracked_positions={pos_trail.symbol: {"entry_price": 3000.0, "peak_price": 3420.0, "opened_at": now.timestamp() - 3600}},
            must_flatten=False,
            flatten_reason="normal",
            cfg=cfg,
            now_utc=now,
        )
        self.assertEqual(len(exits2), 1)
        self.assertIn("trailing_lock", exits2[0].reason)

    def test_us_grid_bootstrap_and_leverage_cap(self) -> None:
        cfg = StrategyConfig()
        # Realistic choppy-uptrend SPY candles during NYSE regular session (RSI ~60, bullish trend)
        candles: list[Candle] = []
        px = 735.0
        ts0 = 1798400000
        for i in range(70):
            step = 0.0014 if (i % 3 != 0) else -0.0011
            nxt = px * (1.0 + step)
            candles.append(Candle(ts=ts0 + i * 900, open=px, high=max(px, nxt) * 1.0008, low=min(px, nxt) * 0.9992, close=nxt, volume=100.0))
            px = nxt
        sig = analyze_underlying("SPY", candles)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertLess(sig.rsi14, cfg.rsi_overbought)

        spy_inst = OptionInstrument(
            "SPY270115C00735000", "SPY", "ALPACA_OPRA", "call", 735.0,
            date(2027, 1, 15), 100.0, 1.0, 1.0, 0.01, True, False, "active",
        )
        spy_q = OptionQuote(spy_inst, sig.spot, 15.10, 15.30, 15.20, 0.17, 0.61, -0.32, 0.013, 5000.0, 1000.0, 18.0, "bs_model")

        intents = evaluate_entries(
            equity=100000.0,
            buying_power=200000.0,
            open_positions=[],
            closing_symbols=set(),
            signals={"SPY": sig},
            quotes_by_underlying={"SPY": [spy_q]},
            cooldowns={},
            symbol_backoff={},
            us_option_fills=0,
            size_multiplier=1.0,
            cfg=cfg,
            order_type_pref="limit",
            now_utc=datetime(2026, 12, 28, 15, 15, tzinfo=timezone.utc),
        )
        self.assertEqual(len(intents), 1)
        it = intents[0]
        self.assertEqual(it.symbol, "SPY270115C00735000")
        self.assertEqual(it.qty_str, "1")
        self.assertEqual(it.order_type, "market")
        self.assertIn("us_grid_anchor", it.reason)
        self.assertLessEqual(it.notional_usd, 100000.0 * cfg.max_us_pos_frac)

    def test_predicted_client_blocks_non_option_order(self) -> None:
        from options_feed import PredictedClient

        client = PredictedClient("https://api.predicted.gg", "dummy-key-never-sent")
        with self.assertRaises(ValueError):
            client.place_order({"asset_class": "crypto", "symbol": "BTC-USD", "side": "buy", "qty": "0.01"})


class TestMultiVariantFleet(unittest.TestCase):
    def test_profit_bank_and_trailing_equity_lock(self) -> None:
        from multi_runner import FleetConfig, evaluate_profit_bank_trigger

        cfg = FleetConfig()
        now = datetime(2026, 12, 29, 16, 0, tzinfo=timezone.utc)

        # Below +2.5%: not armed, not banked
        bank, armed, _ = evaluate_profit_bank_trigger(101500.0, 100000.0, 101800.0, False, 6, 2, 2.0, now, cfg)
        self.assertFalse(bank)
        self.assertFalse(armed)

        # At +3.0%: trailing lock arms, still riding
        bank2, armed2, _ = evaluate_profit_bank_trigger(103000.0, 100000.0, 103000.0, False, 8, 2, 2.0, now, cfg)
        self.assertFalse(bank2)
        self.assertTrue(armed2)

        # Pulls back from +4.0% peak to +2.4% (below 65% retain = +2.6%): banks into cash!
        bank3, armed3, reason3 = evaluate_profit_bank_trigger(102400.0, 100000.0, 104000.0, True, 10, 2, 2.0, now, cfg)
        self.assertTrue(bank3)
        self.assertTrue(armed3)
        self.assertIn("trailing_equity_lock", reason3)

        # Hard profit bank at +6.8%
        bank4, _, reason4 = evaluate_profit_bank_trigger(106800.0, 100000.0, 106800.0, True, 4, 0, 1.0, now, cfg)
        self.assertTrue(bank4)
        self.assertIn("hard_profit_bank", reason4)

    def test_real_leg_pnl_uses_avg_cost_not_model_estimate(self) -> None:
        from multi_runner import compute_real_leg_pnl_pct, normalize_position

        raw = {
            "symbol": "SPY270108C00740000",
            "asset_class": "option",
            "qty": "2",
            "avg_cost": "8.50",
            "cost_basis": "1700.00",
            "mark_price": "5.10",
            "market_value": "1020.00",
            "unrealized_pnl": "-680.00",
            "opened_at": "2026-12-29T14:35:00Z",
        }
        pos = normalize_position(raw, {})
        self.assertIsNotNone(pos)
        assert pos is not None
        self.assertAlmostEqual(pos.avg_cost or 0.0, 8.50, places=4)
        pnl = compute_real_leg_pnl_pct(pos, {})
        self.assertIsNotNone(pnl)
        assert pnl is not None
        self.assertAlmostEqual(pnl, -0.40, places=4)

    def test_select_deribit_directional_contract_prefers_tight_post_race_expiry(self) -> None:
        from multi_runner import FleetConfig, select_deribit_directional_contract

        cfg = FleetConfig()
        inst_jan8 = OptionInstrument("BTC_USDC-8JAN27-49000-C", "BTC-USD", "DERIBIT", "call", 49000.0, date(2027, 1, 8), 1.0, 0.01, 0.01, 5.0, True, False, "active")
        inst_wide = OptionInstrument("BTC_USDC-8JAN27-48500-C", "BTC-USD", "DERIBIT", "call", 48500.0, date(2027, 1, 8), 1.0, 0.01, 0.01, 5.0, True, False, "active")
        q_ok = OptionQuote(inst_jan8, 48500.0, 1450.0, 1480.0, 1465.0, 0.55, 0.46, -60.0, 30.0 / 1465.0, 6.0, 2.0, 9.8, "deribit")
        q_wide = OptionQuote(inst_wide, 48500.0, 1600.0, 1750.0, 1675.0, 0.55, 0.49, -60.0, 150.0 / 1675.0, 10.0, 2.0, 9.8, "deribit")

        picked = select_deribit_directional_contract([q_wide, q_ok], "call", {}, cfg, now_ts=1798550000.0)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.instrument.symbol, "BTC_USDC-8JAN27-49000-C")


if __name__ == "__main__":
    unittest.main()
