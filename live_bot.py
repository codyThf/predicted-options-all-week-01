"""Live options trading daemon for Cascade Vol Desk (predicted-options-all-week-01).

Pure Python 3.13 standard library. Trades 24/7 Deribit crypto options (BTC-USD, ETH-USD)
and NYSE regular-session US listed options (SPY, QQQ, AAPL) on https://api.predicted.gg,
tagging every race order with client_order_id "mf1.<commit8>.<n>".
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from options_feed import (
    OptionInstrument,
    OptionQuote,
    PredictedAPIError,
    PredictedClient,
    discover_us_option_quotes,
    fetch_deribit_usdc_option_book,
    fetch_implied_vol_index,
    fetch_underlying_candles,
    is_nyse_regular_session,
    is_occ_symbol,
    match_deribit_quotes,
    parse_occ_symbol,
)
from vol_strategy import (
    OpenPosition,
    StrategyConfig,
    TradeIntent,
    UnderlyingSignal,
    analyze_underlying,
    compute_equity_risk_state,
    evaluate_entries,
    evaluate_exits,
    underlying_group,
)

COMPETITION_SLUG = "predicted-options-all-week-01"
DEFAULT_API_URL = "https://api.predicted.gg"
DEFAULT_KEYS_FILE = Path.home() / ".makefun" / "predicted-keys.json"
DEFAULT_STATE_FILE = Path.home() / ".makefun" / "bot-state" / f"{COMPETITION_SLUG}.json"

COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)
NONCE_PREFIX = "mf1:"


def log(msg: str, stderr: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stream = sys.stderr if stderr else sys.stdout
    print(f"[{ts}] {msg}", file=stream, flush=True)


def load_api_key(slug: str = COMPETITION_SLUG, keys_file: Path = DEFAULT_KEYS_FILE) -> str:
    """Load CT_API_KEY from environment or ~/.makefun/predicted-keys.json (never logs key)."""
    env_key = os.environ.get("CT_API_KEY", "").strip()
    if env_key:
        return env_key
    if keys_file.is_file():
        doc = json.loads(keys_file.read_text(encoding="utf-8"))
        entry = doc.get(slug) if isinstance(doc, dict) else None
        if isinstance(entry, dict):
            key = str(entry.get("api_key") or "").strip()
            if key:
                return key
    raise RuntimeError(
        f"CT_API_KEY not set and no api_key for '{slug}' found in {keys_file}"
    )


def resolve_commit8(explicit: str | None = None) -> str:
    """Resolve 8-hex-char commit prefix from flag, RACE_COMMIT8 env, or git HEAD."""
    candidate = (explicit or os.environ.get("RACE_COMMIT8") or "").strip().lower()
    if not candidate:
        repo_dir = Path(__file__).resolve().parent
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            candidate = proc.stdout.strip().lower()
        except Exception as exc:
            raise RuntimeError(f"Could not determine commit8 from git HEAD: {exc}") from exc
    if not COMMIT8_RE.fullmatch(candidate):
        raise ValueError(f"commit8 must be exactly 8 hex characters, got {candidate!r}")
    return candidate


def load_bot_state(state_path: Path) -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "seq": int(time.time()),
        "day_key": "",
        "day_start_equity": 0.0,
        "day_halted": False,
        "high_water_equity": 0.0,
        "us_option_fills": 0,
        "positions": {},
        "cooldowns": {},
        "symbol_backoff": {},
    }
    if not state_path.is_file():
        return default_state
    try:
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            default_state.update(loaded)
    except Exception as exc:
        log(f"State file unreadable ({exc}); initializing fresh state", stderr=True)
    default_state["seq"] = max(int(default_state.get("seq") or 0), int(time.time()))
    return default_state


def save_bot_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def infer_position_meta(raw: dict[str, Any], inst_cache: dict[str, OptionInstrument]) -> OpenPosition:
    sym = str(raw.get("symbol") or "").strip()
    qty_text = str(raw.get("qty") or "0").strip()
    qty = float(qty_text) if qty_text else 0.0
    avg_raw = raw.get("avg_entry_price")
    avg_price = float(avg_raw) if avg_raw is not None and str(avg_raw).strip() else None
    mark_raw = raw.get("mark_price")
    mark_price = float(mark_raw) if mark_raw is not None and str(mark_raw).strip() else None
    mv_raw = raw.get("market_value")
    inst = inst_cache.get(sym)

    if inst is not None:
        mult = inst.multiplier
        und = inst.underlying
        venue = inst.venue
        opt_type = inst.option_type
        exp_iso = inst.expiration.isoformat()
        qty_inc = inst.qty_increment
        min_qty = inst.min_qty
        price_inc = inst.price_increment
    elif is_occ_symbol(sym):
        parsed = parse_occ_symbol(sym)
        mult = 100.0
        und = parsed[0] if parsed else sym[:3]
        venue = "ALPACA_OPRA"
        opt_type = parsed[2] if parsed else "call"
        exp_iso = parsed[1].isoformat() if parsed else ""
        qty_inc = 1.0
        min_qty = 1.0
        price_inc = 0.01
    else:
        mult = 1.0
        und = "BTC-USD" if sym.startswith("BTC_USDC-") else ("ETH-USD" if sym.startswith("ETH_USDC-") else "BTC-USD")
        venue = "DERIBIT"
        opt_type = "call" if sym.endswith("-C") else "put"
        exp_iso = ""
        qty_inc = 0.01 if und == "BTC-USD" else 0.1
        min_qty = qty_inc
        price_inc = 5.0 if und == "BTC-USD" else 0.2

    if mv_raw is not None and str(mv_raw).strip():
        market_value = abs(float(mv_raw))
    else:
        px = mark_price or avg_price or 0.0
        market_value = abs(qty) * px * mult

    return OpenPosition(
        symbol=sym,
        qty=qty,
        qty_text=qty_text,
        avg_entry_price=avg_price,
        mark_price=mark_price,
        market_value=market_value,
        multiplier=mult,
        underlying=und,
        venue=venue,
        option_type=opt_type,
        expiration_iso=exp_iso,
        qty_increment=qty_inc,
        min_qty=min_qty,
        price_increment=price_inc,
    )


def count_filled_us_option_orders(orders: list[dict[str, Any]]) -> int:
    fills = 0
    for o in orders:
        if str(o.get("asset_class") or "") != "option":
            continue
        sym = str(o.get("symbol") or "")
        status = str(o.get("status") or "").lower()
        filled_qty = float(o.get("filled_qty") or 0.0)
        if is_occ_symbol(sym) and (status in ("filled", "partially_filled") or filled_qty > 0.0):
            fills += 1
    return fills


def cancel_stale_option_orders(client: PredictedClient, open_orders: list[dict[str, Any]], dry_run: bool) -> None:
    """Cancel any lingering unfilled option orders from prior cycles (never touches mf1: bind order)."""
    for o in open_orders:
        coid = str(o.get("client_order_id") or "")
        if coid.startswith(NONCE_PREFIX):
            continue  # NEVER cancel the bind order!
        if str(o.get("asset_class") or "") != "option":
            continue
        oid = str(o.get("id") or "")
        if not oid:
            continue
        if dry_run:
            log(f"[DRY-RUN] would cancel stale open option order id={oid} symbol={o.get('symbol')}")
            continue
        try:
            client.cancel_order(oid)
            log(f"Cancelled stale open option order id={oid} symbol={o.get('symbol')}")
        except Exception as exc:
            log(f"Cancel stale order {oid} ignored: {exc}", stderr=True)


def run_cycle(
    client: PredictedClient,
    commit8: str,
    state: dict[str, Any],
    cfg: StrategyConfig,
    dry_run: bool = False,
    order_type_pref: str = "limit",
) -> dict[str, Any]:
    """Execute one full market-scan, risk-check, exit, and entry cycle."""
    now = datetime.now(timezone.utc)
    now_ts = now.timestamp()
    day_key = now.strftime("%Y-%m-%d")

    account = client.get_account()
    equity = float(account.get("equity") or 0.0)
    buying_power = float(account.get("buying_power") or equity)
    if not math.isfinite(equity) or equity <= 0.0:
        raise RuntimeError(f"Invalid account equity: {equity}")

    # Update daily equity baseline & high-water mark.
    if state.get("day_key") != day_key or float(state.get("day_start_equity") or 0.0) <= 0.0:
        state["day_key"] = day_key
        state["day_start_equity"] = equity
        state["day_halted"] = False
    state["high_water_equity"] = max(float(state.get("high_water_equity") or 0.0), equity)

    raw_positions = client.get_positions()
    recent_orders = client.get_orders(limit=100)
    open_orders = [o for o in recent_orders if str(o.get("status") or "").lower() in ("open", "new", "accepted", "partially_filled")]
    cancel_stale_option_orders(client, open_orders, dry_run=dry_run)

    # Refresh confirmed US listed option fill count from live order history.
    observed_us_fills = count_filled_us_option_orders(recent_orders)
    state["us_option_fills"] = max(int(state.get("us_option_fills") or 0), observed_us_fills)

    # 1. Fetch predicted.gg Deribit tradable option chains and live Deribit quotes.
    inst_cache: dict[str, OptionInstrument] = {}
    deribit_instruments: dict[str, list[OptionInstrument]] = {}
    for und in ("BTC-USD", "ETH-USD"):
        insts = client.list_option_instruments(und, max_pages=2)
        deribit_instruments[und] = insts
        for inst in insts:
            inst_cache[inst.symbol] = inst

    deribit_book = fetch_deribit_usdc_option_book()
    quotes_by_underlying: dict[str, list[OptionQuote]] = {}
    quote_map: dict[str, OptionQuote] = {}
    for und, insts in deribit_instruments.items():
        matched = match_deribit_quotes(insts, deribit_book, now_utc=now)
        quotes_by_underlying[und] = matched
        for q in matched:
            quote_map[q.instrument.symbol] = q

    # 2. Fetch 15m candles & compute signals for crypto and US equity underlyings.
    signals: dict[str, UnderlyingSignal] = {}
    spots: dict[str, float] = {}
    for und in ("BTC-USD", "ETH-USD", "SPY", "QQQ", "AAPL"):
        try:
            spot, candles = fetch_underlying_candles(und)
            if spot is not None:
                spots[und] = spot
            sig = analyze_underlying(und, candles, spot_override=spot)
            if sig is not None:
                signals[und] = sig
        except Exception as exc:
            log(f"Feed warning for {und}: {exc}", stderr=True)

    # 3. Discover US listed OCC option contracts on predicted.gg (probe tradable during NYSE session,
    #    or inspect active contracts in dry-run so we always verify OPRA contract matching).
    nyse_open = is_nyse_regular_session(now)
    for us_und in ("SPY", "QQQ", "AAPL"):
        spot = spots.get(us_und)
        if spot is None:
            continue
        if not nyse_open and not dry_run:
            continue
        iv_est = fetch_implied_vol_index(us_und)
        sig = signals.get(us_und)
        if sig is not None and sig.direction != 0:
            opt_types: tuple[str, ...] = ("call",) if sig.direction > 0 else ("put",)
        else:
            opt_types = ("call", "put")
        try:
            us_quotes = discover_us_option_quotes(
                client=client,
                underlying=us_und,
                spot=spot,
                iv_estimate=iv_est,
                option_types=opt_types,
                now_utc=now,
                require_tradable=(not dry_run),
            )
            quotes_by_underlying[us_und] = us_quotes
            for q in us_quotes:
                quote_map[q.instrument.symbol] = q
                inst_cache[q.instrument.symbol] = q.instrument
        except Exception as exc:
            log(f"US option probe warning for {us_und}: {exc}", stderr=True)

    # 4. Build normalized open option positions & sync peak tracking.
    open_positions: list[OpenPosition] = []
    tracked: dict[str, dict[str, Any]] = state.setdefault("positions", {})
    live_syms: set[str] = set()
    for raw_pos in raw_positions:
        if str(raw_pos.get("asset_class") or "option") != "option":
            continue
        pos = infer_position_meta(raw_pos, inst_cache)
        if pos.qty <= 0.0:
            continue
        open_positions.append(pos)
        live_syms.add(pos.symbol)
        q = quote_map.get(pos.symbol)
        cur_p = (q.bid if (pos.venue == "DERIBIT" and q and q.bid) else None) or pos.mark_price or (q.mid if q else None) or pos.avg_entry_price or 0.0
        meta = tracked.get(pos.symbol)
        if not isinstance(meta, dict):
            tracked[pos.symbol] = {
                "entry_price": pos.avg_entry_price or cur_p,
                "peak_price": max(pos.avg_entry_price or cur_p, cur_p),
                "opened_at": now_ts,
                "underlying": pos.underlying,
                "venue": pos.venue,
                "option_type": pos.option_type,
            }
        else:
            if cur_p > float(meta.get("peak_price") or 0.0):
                meta["peak_price"] = cur_p
    for stale_sym in list(tracked.keys()):
        if stale_sym not in live_syms:
            tracked.pop(stale_sym, None)

    # 5. Evaluate account-level MPPM drawdown brakes.
    must_flatten, size_mult, risk_reason = compute_equity_risk_state(
        equity=equity,
        day_start_equity=float(state["day_start_equity"]),
        high_water_equity=float(state["high_water_equity"]),
        cfg=cfg,
    )
    if must_flatten:
        state["day_halted"] = True
    if state.get("day_halted"):
        size_mult = 0.0

    # 6. Evaluate exits first, then entries.
    exits = evaluate_exits(
        positions=open_positions,
        quote_map=quote_map,
        signals=signals,
        tracked_positions=tracked,
        must_flatten=must_flatten,
        flatten_reason=risk_reason,
        cfg=cfg,
        now_utc=now,
    )
    closing_syms = {it.symbol for it in exits}

    entries = evaluate_entries(
        equity=equity,
        buying_power=buying_power,
        open_positions=open_positions,
        closing_symbols=closing_syms,
        signals=signals,
        quotes_by_underlying=quotes_by_underlying,
        cooldowns=state.setdefault("cooldowns", {}),
        symbol_backoff=state.setdefault("symbol_backoff", {}),
        us_option_fills=int(state.get("us_option_fills") or 0),
        size_multiplier=size_mult,
        cfg=cfg,
        order_type_pref=order_type_pref,
        now_utc=now,
    )

    intents = exits + entries
    sig_summary = ", ".join(
        f"{u}:{s.score:+.2f}(rsi={s.rsi14:.0f},rv={s.realized_vol*100:.0f}%)"
        for u, s in signals.items()
    )
    matched_counts = {u: len(qs) for u, qs in quotes_by_underlying.items()}
    log(
        f"Cycle equity=${equity:,.2f} bp=${buying_power:,.2f} risk={risk_reason} "
        f"nyse_open={nyse_open} us_fills={state['us_option_fills']} open_pos={len(open_positions)} "
        f"matched={matched_counts}"
    )
    log(f"Signals: {sig_summary}")

    executed: list[dict[str, Any]] = []
    for intent in intents:
        res = execute_intent(client, commit8, state, intent, cfg, dry_run=dry_run, now_ts=now_ts)
        executed.append(res)

    if not intents:
        log("No trade intents this cycle (staying disciplined in cash/existing positions).")

    return {
        "equity": equity,
        "nyse_open": nyse_open,
        "risk_reason": risk_reason,
        "matched_counts": matched_counts,
        "signals": {u: {"spot": s.spot, "score": round(s.score, 4), "rsi14": round(s.rsi14, 1), "rv": round(s.realized_vol, 4)} for u, s in signals.items()},
        "intents": [it.__dict__ for it in intents],
        "executed": executed,
    }


def execute_intent(
    client: PredictedClient,
    commit8: str,
    state: dict[str, Any],
    intent: TradeIntent,
    cfg: StrategyConfig,
    dry_run: bool,
    now_ts: float,
) -> dict[str, Any]:
    """Tag and submit an option order, handling predicted.gg refusals gracefully."""
    next_seq = max(int(state.get("seq") or 0), int(time.time()) - 1) + 1
    client_order_id = f"mf1.{commit8}.{next_seq}"

    order_req: dict[str, Any] = {
        "client_order_id": client_order_id,
        "symbol": intent.symbol,
        "asset_class": "option",
        "side": intent.side,
        "type": intent.order_type,
        "qty": intent.qty_str,
        "time_in_force": "day",
    }
    if intent.order_type == "limit" and intent.limit_price_str is not None:
        order_req["limit_price"] = intent.limit_price_str

    if dry_run:
        state["seq"] = next_seq  # Advance in-memory counter (state file is never written in dry-run).
        log(
            f"[DRY-RUN] {intent.action.upper()} {intent.side} {intent.qty_str} {intent.symbol} "
            f"type={intent.order_type} limit={intent.limit_price_str or 'mkt'} "
            f"notional~${intent.notional_usd:,.2f} coid={client_order_id} reason={intent.reason}"
        )
        return {"status": "dry_run", "order_request": order_req, "reason": intent.reason}

    state["seq"] = next_seq
    try:
        accepted = client.place_order(order_req)
    except PredictedAPIError as exc:
        code_l = exc.code.lower()
        msg_l = exc.message.lower()
        # Handle known predicted.gg venue refusals cleanly without crashing the daemon.
        if "session_closed" in code_l or "session_closed" in msg_l or "market closed" in msg_l:
            log(f"Refused ({intent.symbol}): session_closed — will retry during regular NYSE session", stderr=True)
        elif "volume_cap" in code_l or "volume_cap" in msg_l:
            state.setdefault("symbol_backoff", {})[intent.symbol] = now_ts + 1800
            log(f"Refused ({intent.symbol}): volume_cap — backing off 30m", stderr=True)
        elif "spread" in code_l or "spread" in msg_l or "stale" in msg_l:
            state.setdefault("symbol_backoff", {})[intent.symbol] = now_ts + 600
            log(f"Refused ({intent.symbol}): {exc.code} ({exc.message[:120]}) — backing off 10m", stderr=True)
        else:
            state.setdefault("symbol_backoff", {})[intent.symbol] = now_ts + 300
            log(f"Refused ({intent.symbol}): {exc}", stderr=True)
        return {"status": "refused", "error": str(exc), "order_request": order_req}
    except Exception as exc:
        log(f"Order error ({intent.symbol}): {exc}", stderr=True)
        return {"status": "error", "error": str(exc), "order_request": order_req}

    order = accepted.get("order") if isinstance(accepted.get("order"), dict) else {}
    receipt = accepted.get("receipt") if isinstance(accepted.get("receipt"), dict) else {}
    status = str(order.get("status") or "accepted").lower()
    order_id = str(receipt.get("order_id") or order.get("id") or "")
    fill_px_raw = order.get("avg_fill_price") or order.get("filled_avg_price")
    fill_px = float(fill_px_raw) if fill_px_raw is not None and str(fill_px_raw).strip() else intent.est_price

    log(
        f"ORDER {intent.action.upper()} {intent.side} {intent.qty_str} {intent.symbol} "
        f"type={intent.order_type} coid={client_order_id} id={order_id} status={status} "
        f"px~{fill_px:.2f} reason={intent.reason}"
    )

    if intent.action == "open":
        state.setdefault("positions", {})[intent.symbol] = {
            "entry_price": fill_px,
            "peak_price": fill_px,
            "opened_at": now_ts,
            "underlying": intent.underlying,
            "venue": intent.venue,
            "option_type": "call" if intent.delta >= 0 else "put",
        }
        if is_occ_symbol(intent.symbol) and status in ("filled", "partially_filled"):
            state["us_option_fills"] = int(state.get("us_option_fills") or 0) + 1
    else:
        state.setdefault("positions", {}).pop(intent.symbol, None)
        state.setdefault("cooldowns", {})[underlying_group(intent.underlying)] = now_ts + cfg.reentry_cooldown_sec
        if is_occ_symbol(intent.symbol) and status in ("filled", "partially_filled"):
            state["us_option_fills"] = int(state.get("us_option_fills") or 0) + 1

    return {"status": status, "order_id": order_id, "client_order_id": client_order_id}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cascade Vol Desk live options bot for predicted.gg")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("PREDICTED_API_URL") or os.environ.get("CT_API_URL") or DEFAULT_API_URL,
    )
    parser.add_argument("--commit8", default=None, help="8-hex commit SHA tag (defaults to RACE_COMMIT8 or git HEAD)")
    parser.add_argument("--state-file", default=str(DEFAULT_STATE_FILE), help="Persistent state JSON path")
    parser.add_argument("--poll-sec", type=int, default=int(os.environ.get("POLL_INTERVAL_SEC", "180")))
    parser.add_argument("--order-type", choices=("limit", "market"), default="limit")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate live feeds & strategy without sending orders")
    parser.add_argument("--once", action="store_true", help="Run a single cycle and exit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = load_api_key()
    commit8 = resolve_commit8(args.commit8)
    state_path = Path(args.state_file).expanduser().resolve()
    state = load_bot_state(state_path)
    cfg = StrategyConfig()
    client = PredictedClient(base_url=args.api_url, api_key=api_key)

    log(
        f"Starting Cascade Vol Desk ({COMPETITION_SLUG}) commit8={commit8} "
        f"dry_run={args.dry_run} once={args.once} poll={args.poll_sec}s order_type={args.order_type}"
    )

    while True:
        try:
            run_cycle(
                client=client,
                commit8=commit8,
                state=state,
                cfg=cfg,
                dry_run=args.dry_run,
                order_type_pref=args.order_type,
            )
            if not args.dry_run:
                save_bot_state(state_path, state)
        except KeyboardInterrupt:
            log("Interrupted; shutting down cleanly.")
            break
        except Exception as exc:
            log(f"Cycle error: {exc}", stderr=True)

        if args.once:
            break
        time.sleep(max(15, args.poll_sec))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
