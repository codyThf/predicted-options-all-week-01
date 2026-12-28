"""MPPM (gamma=10) volatility & trend options strategy for Cascade Vol Desk.

Pure Python 3.13 standard library. Designs low-variance, drawdown-controlled
directional long-option trades across Deribit crypto options (24/7) and US listed
OPRA options (NYSE regular session), targeting smooth positive daily returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR
import math
from typing import Any

from options_feed import (
    Candle,
    OptionInstrument,
    OptionQuote,
    compute_dte,
    is_nyse_market_open,
    is_nyse_regular_session,
    is_occ_symbol,
)


@dataclass(frozen=True)
class StrategyConfig:
    # Premium risk allocation (kept small so gamma=10 variance penalty stays minimal).
    # US equity options carry ~3x higher notional leverage per dollar of premium than crypto options,
    # so we cap US option premium tighter to equalize equity-level volatility contribution.
    min_pos_frac: float = 0.015
    max_pos_frac: float = 0.035
    max_us_pos_frac: float = 0.022
    max_total_premium_frac: float = 0.105
    max_open_positions: int = 3

    # Equity drawdown circuit breakers.
    daily_loss_limit_pct: float = 0.006   # -0.60% daily equity stop -> flatten & halt day
    peak_dd_throttle_pct: float = 0.015   # -1.50% from HWM -> 50% size throttle
    peak_dd_halt_pct: float = 0.025       # -2.50% from HWM -> flatten & halt

    # Option contract filters.
    min_dte: float = 8.0
    max_dte: float = 38.0
    force_exit_dte: float = 3.0
    min_abs_delta: float = 0.45
    max_abs_delta: float = 0.70
    target_abs_delta: float = 0.58
    max_deribit_spread_pct: float = 0.045  # strictly below predicted.gg's 5% penalty threshold
    max_iv_to_rv_ratio: float = 2.60       # blocks panic vol spikes while allowing calm trends
    min_btc_premium: float = 800.0
    min_eth_premium: float = 45.0
    min_us_premium: float = 2.00

    # Directional entry thresholds.
    entry_threshold: float = 0.34
    us_grid_bootstrap_threshold: float = 0.14
    rsi_overbought: float = 74.0
    rsi_oversold: float = 26.0

    # Option-level exit rules (tightened for MPPM gamma=10 variance control).
    take_profit_pct: float = 0.14
    aged_take_profit_pct: float = 0.10
    aged_hours: float = 8.0
    trailing_arm_pct: float = 0.07
    trailing_floor_pct: float = 0.03
    trailing_wide_arm_pct: float = 0.11
    trailing_drawback_pct: float = 0.035
    stop_loss_pct: float = 0.09
    reversal_exit_score: float = 0.38
    max_hold_hours: float = 36.0
    reentry_cooldown_sec: int = 1200


@dataclass(frozen=True)
class UnderlyingSignal:
    underlying: str
    spot: float
    score: float            # composite directional conviction in [-1.0, +1.0]
    direction: int          # +1 bullish (call), -1 bearish (put), 0 flat
    ema_fast: float
    ema_mid: float
    ema_slow: float
    rsi14: float
    atr_pct: float
    realized_vol: float     # annualized decimal RV
    roc_short: float
    roc_med: float
    bars: int


@dataclass
class OpenPosition:
    symbol: str
    qty: float
    qty_text: str
    avg_entry_price: float | None
    mark_price: float | None
    market_value: float
    multiplier: float
    underlying: str
    venue: str
    option_type: str
    expiration_iso: str = ""
    qty_increment: float = 0.01
    min_qty: float = 0.01
    price_increment: float = 0.01


@dataclass(frozen=True)
class TradeIntent:
    action: str             # "open" or "close"
    side: str               # "buy" or "sell"
    symbol: str
    underlying: str
    venue: str
    qty_str: str
    est_price: float
    limit_price_str: str | None
    order_type: str         # "market" or "limit"
    notional_usd: float
    reason: str
    score: float = 0.0
    delta: float = 0.0
    spread_pct: float = 0.0


def _decimal_str(val: Decimal) -> str:
    norm = val.normalize()
    text = format(norm, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def floor_qty_to_increment(qty: float, qty_increment: float, min_qty: float) -> str | None:
    """Round quantity down to an exact multiple of qty_increment; return None if < min_qty."""
    if not math.isfinite(qty) or qty <= 0.0:
        return None
    if not math.isfinite(qty_increment) or qty_increment <= 0.0:
        qty_increment = min_qty if min_qty > 0.0 else 0.01
    d_qty = Decimal(str(qty))
    d_inc = Decimal(str(qty_increment))
    d_min = Decimal(str(min_qty))
    steps = (d_qty / d_inc).to_integral_value(rounding=ROUND_DOWN)
    floored = steps * d_inc
    if floored < d_min or floored <= 0:
        return None
    return _decimal_str(floored)


def round_price_to_increment(price: float, price_increment: float, side: str) -> str:
    """Round limit price to venue price_increment (ceil on buy, floor on sell)."""
    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"Invalid price for rounding: {price}")
    if not math.isfinite(price_increment) or price_increment <= 0.0:
        price_increment = 0.01
    d_price = Decimal(str(price))
    d_inc = Decimal(str(price_increment))
    rounding = ROUND_CEILING if side.lower() == "buy" else ROUND_FLOOR
    ticks = (d_price / d_inc).to_integral_value(rounding=rounding)
    if ticks <= 0:
        ticks = Decimal(1)
    return _decimal_str(ticks * d_inc)


def underlying_group(underlying: str) -> str:
    u = underlying.upper().strip()
    if u.startswith("BTC"):
        return "BTC"
    if u.startswith("ETH"):
        return "ETH"
    return "US_EQ"


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    alpha = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _compute_rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) <= period:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        delta = closes[i] - closes[i - 1]
        if delta >= 0.0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period
    for i in range(period + 1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gain = delta if delta > 0.0 else 0.0
        loss = -delta if delta < 0.0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
    if avg_loss <= 1e-12:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) < 2:
        return 0.0
    trs: list[float] = []
    for i in range(1, len(candles)):
        prev_c = candles[i - 1].close
        c = candles[i]
        tr = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
        trs.append(tr)
    if len(trs) <= period:
        return sum(trs) / len(trs)
    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period
    return atr


def _window_vol(rets: list[float], bars_per_year: float) -> float:
    if len(rets) < 4:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
    return math.sqrt(var * bars_per_year)


def _compute_realized_vol(closes: list[float], bars_per_year: float, is_crypto: bool) -> float:
    floor_rv = 0.30 if is_crypto else 0.10
    if len(closes) < 12:
        return 0.48 if is_crypto else 0.18
    rets: list[float] = []
    for i in range(1, len(closes)):
        if closes[i - 1] > 0.0 and closes[i] > 0.0:
            rets.append(math.log(closes[i] / closes[i - 1]))
    if len(rets) < 8:
        return 0.48 if is_crypto else 0.18
    rv_short = _window_vol(rets[-48:], bars_per_year)
    rv_full = _window_vol(rets, bars_per_year)
    return max(floor_rv, min(2.50, max(rv_short, rv_full)))


def analyze_underlying(underlying: str, candles: list[Candle], spot_override: float | None = None) -> UnderlyingSignal | None:
    """Compute multi-factor trend, momentum, RSI, ATR, and realized vol signal."""
    if len(candles) < 24:
        return None
    closes = [c.close for c in candles if c.close > 0.0 and math.isfinite(c.close)]
    if len(closes) < 24:
        return None
    spot = spot_override if (spot_override is not None and spot_override > 0.0) else closes[-1]

    ema8 = _ema_series(closes, 8)[-1]
    ema21 = _ema_series(closes, 21)[-1]
    ema55 = _ema_series(closes, min(55, len(closes)))[-1]
    rsi14 = _compute_rsi(closes, 14)
    atr = _compute_atr(candles, 14)
    atr_pct = max(0.0005, atr / spot)

    # 15m bars/year: crypto runs 24/7 (35,040 bars/yr); US equities run 6.5h x 252d (6,552 bars/yr).
    is_crypto = underlying.upper().startswith(("BTC", "ETH"))
    bars_per_year = 365.0 * 96.0 if is_crypto else 252.0 * 26.0
    rv = _compute_realized_vol(closes, bars_per_year, is_crypto=is_crypto)

    look_short = min(12, len(closes) - 1)
    look_med = min(32, len(closes) - 1)
    roc_short = (closes[-1] - closes[-1 - look_short]) / closes[-1 - look_short]
    roc_med = (closes[-1] - closes[-1 - look_med]) / closes[-1 - look_med]

    # Trend structure normalized by ATR so crypto and SPY are on the exact same scale.
    fast_spread = (ema8 - ema21) / (spot * atr_pct)
    macro_spread = (ema21 - ema55) / (spot * atr_pct)
    trend_comp = math.tanh(0.60 * fast_spread + 0.40 * macro_spread)

    # Momentum alignment normalized by expected multi-bar volatility.
    mom_short_z = roc_short / (atr_pct * math.sqrt(look_short))
    mom_med_z = roc_med / (atr_pct * math.sqrt(look_med))
    mom_comp = math.tanh(0.55 * mom_short_z + 0.45 * mom_med_z)

    # Slight mean-reversion penalty when stretched into extreme RSI.
    rsi_tilt = math.tanh((rsi14 - 50.0) / 18.0) * 0.15
    raw_score = 0.50 * trend_comp + 0.40 * mom_comp + rsi_tilt

    # Penalize conflicting short vs medium momentum (choppy whipsaw filter).
    if roc_short * roc_med < 0.0:
        raw_score *= 0.65

    score = max(-1.0, min(1.0, raw_score))
    direction = 1 if score > 0.0 else (-1 if score < 0.0 else 0)

    return UnderlyingSignal(
        underlying=underlying,
        spot=spot,
        score=score,
        direction=direction,
        ema_fast=ema8,
        ema_mid=ema21,
        ema_slow=ema55,
        rsi14=rsi14,
        atr_pct=atr_pct,
        realized_vol=rv,
        roc_short=roc_short,
        roc_med=roc_med,
        bars=len(closes),
    )


def select_best_contract(
    quotes: list[OptionQuote],
    signal: UnderlyingSignal,
    cfg: StrategyConfig,
) -> OptionQuote | None:
    """Rank and choose the highest-quality liquid near-ATM/slightly-ITM option."""
    if signal.direction == 0:
        return None
    wanted_type = "call" if signal.direction > 0 else "put"

    best_quote: OptionQuote | None = None
    best_rank = -1e9

    for q in quotes:
        inst = q.instrument
        if inst.option_type != wanted_type:
            continue
        if not (cfg.min_dte <= q.dte <= cfg.max_dte):
            continue
        abs_delta = abs(q.delta)
        if not (cfg.min_abs_delta <= abs_delta <= cfg.max_abs_delta):
            continue
        if q.mid <= 0.0:
            continue

        is_deribit = inst.venue == "DERIBIT"
        if is_deribit:
            if q.bid is None or q.ask is None or q.bid <= 0.0 or q.ask <= 0.0:
                continue
            if q.spread_pct > cfg.max_deribit_spread_pct:
                continue
            min_prem = cfg.min_btc_premium if inst.underlying.startswith("BTC") else cfg.min_eth_premium
            if q.mid < min_prem:
                continue
        else:
            if q.mid < cfg.min_us_premium:
                continue

        # IV vs realized volatility value check (avoid overpaying in vol blowouts).
        iv_rv_ratio = q.mark_iv / max(0.10, signal.realized_vol)
        if is_deribit and iv_rv_ratio > cfg.max_iv_to_rv_ratio:
            continue

        # Composite contract quality score (higher is better).
        spread_score = max(0.0, 1.0 - (q.spread_pct / max(0.01, cfg.max_deribit_spread_pct)))
        delta_score = max(0.0, 1.0 - abs(abs_delta - cfg.target_abs_delta) / 0.25)
        dte_score = max(0.0, 1.0 - abs(q.dte - 22.0) / 22.0)
        oi_score = min(1.0, math.log1p(max(0.0, q.open_interest)) / 4.5)
        iv_value_score = max(0.0, min(1.2, 1.25 - 0.5 * iv_rv_ratio))

        rank = (
            0.34 * spread_score
            + 0.28 * delta_score
            + 0.16 * dte_score
            + 0.12 * oi_score
            + 0.10 * iv_value_score
        )
        if rank > best_rank:
            best_rank = rank
            best_quote = q

    return best_quote


def compute_equity_risk_state(
    equity: float,
    day_start_equity: float,
    high_water_equity: float,
    cfg: StrategyConfig,
) -> tuple[bool, float, str]:
    """Return (must_flatten_and_halt, size_multiplier, reason)."""
    if equity <= 0.0:
        return True, 0.0, "non_positive_equity"
    if day_start_equity > 0.0:
        daily_ret = (equity - day_start_equity) / day_start_equity
        if daily_ret <= -cfg.daily_loss_limit_pct:
            return True, 0.0, f"daily_loss_breaker({daily_ret * 100:.2f}%)"
    if high_water_equity > 0.0:
        dd = (high_water_equity - equity) / high_water_equity
        if dd >= cfg.peak_dd_halt_pct:
            return True, 0.0, f"peak_drawdown_halt(-{dd * 100:.2f}%)"
        if dd >= cfg.peak_dd_throttle_pct:
            return False, 0.50, f"peak_drawdown_throttle(-{dd * 100:.2f}%)"
    return False, 1.0, "normal"


def _resolve_position_price(pos: OpenPosition, quote_map: dict[str, OptionQuote]) -> float | None:
    q = quote_map.get(pos.symbol)
    if pos.venue == "DERIBIT" and q is not None:
        if q.bid is not None and q.bid > 0.0:
            return q.bid
        if q.mid > 0.0:
            return q.mid
    if pos.mark_price is not None and pos.mark_price > 0.0:
        return pos.mark_price
    if q is not None and q.mid > 0.0:
        return q.mid
    return pos.avg_entry_price


def evaluate_exits(
    positions: list[OpenPosition],
    quote_map: dict[str, OptionQuote],
    signals: dict[str, UnderlyingSignal],
    tracked_positions: dict[str, dict[str, Any]],
    must_flatten: bool,
    flatten_reason: str,
    cfg: StrategyConfig,
    now_utc: datetime | None = None,
) -> list[TradeIntent]:
    """Evaluate stop-loss, take-profit, trailing lock, reversal, theta time-stop, and DTE exits."""
    now = now_utc or datetime.now(timezone.utc)
    now_ts = now.timestamp()
    nyse_open = is_nyse_market_open(now)
    intents: list[TradeIntent] = []

    for pos in positions:
        if pos.qty <= 0.0:
            continue
        is_us = pos.venue == "ALPACA_OPRA" or is_occ_symbol(pos.symbol)
        if is_us and not nyse_open:
            continue

        cur_price = _resolve_position_price(pos, quote_map)
        meta = tracked_positions.get(pos.symbol, {})
        entry_price = float(meta.get("entry_price") or pos.avg_entry_price or (cur_price or 0.0))
        peak_price = max(float(meta.get("peak_price") or entry_price), cur_price or entry_price)
        opened_at = float(meta.get("opened_at") or now_ts)
        held_hours = max(0.0, (now_ts - opened_at) / 3600.0)

        reason: str | None = None
        if must_flatten:
            reason = f"circuit_breaker:{flatten_reason}"

        # Near-expiry protection (avoid physical assignment / 0DTE gamma cliff).
        if reason is None and pos.expiration_iso:
            try:
                from datetime import date
                exp_d = date.fromisoformat(pos.expiration_iso[:10])
                dte = compute_dte(exp_d, now, is_deribit=not is_us)
                if dte < cfg.force_exit_dte:
                    reason = f"dte_guard({dte:.1f}d)"
            except ValueError:
                pass

        if reason is None and cur_price is not None and entry_price > 0.0:
            pnl_pct = (cur_price - entry_price) / entry_price
            peak_pnl_pct = (peak_price - entry_price) / entry_price

            if pnl_pct <= -cfg.stop_loss_pct:
                reason = f"stop_loss({pnl_pct * 100:.1f}%)"
            elif pnl_pct >= cfg.take_profit_pct:
                reason = f"take_profit({pnl_pct * 100:.1f}%)"
            elif held_hours >= cfg.aged_hours and pnl_pct >= cfg.aged_take_profit_pct:
                reason = f"aged_take_profit({pnl_pct * 100:.1f}%/{held_hours:.1f}h)"
            elif peak_pnl_pct >= cfg.trailing_wide_arm_pct and cur_price <= peak_price * (1.0 - cfg.trailing_drawback_pct):
                reason = f"trailing_lock(pnl={pnl_pct * 100:.1f}%,peak={peak_pnl_pct * 100:.1f}%)"
            elif peak_pnl_pct >= cfg.trailing_arm_pct and pnl_pct <= cfg.trailing_floor_pct:
                reason = f"profit_floor_lock(pnl={pnl_pct * 100:.1f}%,peak={peak_pnl_pct * 100:.1f}%)"
            elif held_hours >= cfg.max_hold_hours and pnl_pct < 0.05:
                reason = f"theta_time_stop({held_hours:.1f}h,pnl={pnl_pct * 100:.1f}%)"

        # Signal reversal exit (only after minimum 20m hold so we don't churn on a single bar).
        if reason is None and held_hours >= 0.35:
            sig = signals.get(pos.underlying)
            if sig is not None:
                is_call = pos.option_type == "call"
                if is_call and sig.score <= -cfg.reversal_exit_score:
                    reason = f"signal_reversal(score={sig.score:.2f})"
                elif (not is_call) and sig.score >= cfg.reversal_exit_score:
                    reason = f"signal_reversal(score={sig.score:.2f})"

        if reason is None:
            continue

        sell_qty = pos.qty_text.strip()
        if not sell_qty or float(sell_qty) <= 0.0:
            sell_qty = floor_qty_to_increment(pos.qty, pos.qty_increment, pos.min_qty) or ""
        if not sell_qty:
            continue

        est_p = cur_price if (cur_price is not None and cur_price > 0.0) else (entry_price if entry_price > 0.0 else 1.0)
        notional = float(sell_qty) * est_p * pos.multiplier
        intents.append(
            TradeIntent(
                action="close",
                side="sell",
                symbol=pos.symbol,
                underlying=pos.underlying,
                venue=pos.venue,
                qty_str=sell_qty,
                est_price=est_p,
                limit_price_str=None,  # Always market on exits so stops never hang unfilled.
                order_type="market",
                notional_usd=notional,
                reason=reason,
            )
        )

    return intents


def evaluate_entries(
    equity: float,
    buying_power: float,
    open_positions: list[OpenPosition],
    closing_symbols: set[str],
    signals: dict[str, UnderlyingSignal],
    quotes_by_underlying: dict[str, list[OptionQuote]],
    cooldowns: dict[str, float],
    symbol_backoff: dict[str, float],
    us_option_fills: int,
    size_multiplier: float,
    cfg: StrategyConfig,
    order_type_pref: str = "limit",
    now_utc: datetime | None = None,
) -> list[TradeIntent]:
    """Generate disciplined new option entries respecting MPPM caps and NYSE grid alignment."""
    if equity <= 0.0 or size_multiplier <= 0.0:
        return []
    now = now_utc or datetime.now(timezone.utc)
    now_ts = now.timestamp()
    nyse_entry_open = is_nyse_regular_session(now)

    remaining_positions = [p for p in open_positions if p.symbol not in closing_symbols and p.qty > 0.0]
    active_groups = {underlying_group(p.underlying) for p in remaining_positions}
    total_open_premium = sum(max(0.0, p.market_value) for p in remaining_positions)
    max_total_premium = equity * cfg.max_total_premium_frac

    if len(remaining_positions) >= cfg.max_open_positions or total_open_premium >= max_total_premium * 0.92:
        return []

    # Candidate ordering: if we have 0 US listed option fills and NYSE is open, prioritize SPY first!
    underlyings_order = ["SPY", "QQQ", "AAPL", "BTC-USD", "ETH-USD"] if (us_option_fills == 0 and nyse_entry_open) else ["BTC-USD", "ETH-USD", "SPY", "QQQ", "AAPL"]

    intents: list[TradeIntent] = []
    used_groups = set(active_groups)
    slots_left = cfg.max_open_positions - len(remaining_positions)
    premium_used = total_open_premium

    for und in underlyings_order:
        if slots_left <= 0:
            break
        grp = underlying_group(und)
        if grp in used_groups:
            continue
        if cooldowns.get(grp, 0.0) > now_ts:
            continue

        is_us_und = grp == "US_EQ"
        if is_us_und and not nyse_entry_open:
            continue

        sig = signals.get(und)
        if sig is None:
            continue

        # NYSE grid bootstrap: if we have zero US fills so far, allow a clean 1-contract SPY trade
        # on moderate directional alignment so the competition window aligns to the 252-day NYSE grid.
        is_us_bootstrap = is_us_und and us_option_fills == 0 and und == "SPY"
        threshold = cfg.us_grid_bootstrap_threshold if is_us_bootstrap else cfg.entry_threshold
        if abs(sig.score) < threshold:
            continue

        # Overextension guard: avoid buying calls into RSI > 74 or puts into RSI < 26.
        if sig.direction > 0 and sig.rsi14 > cfg.rsi_overbought:
            continue
        if sig.direction < 0 and sig.rsi14 < cfg.rsi_oversold:
            continue

        raw_quotes = quotes_by_underlying.get(und, [])
        eligible_quotes = [q for q in raw_quotes if symbol_backoff.get(q.instrument.symbol, 0.0) <= now_ts]
        chosen = select_best_contract(eligible_quotes, sig, cfg)
        if chosen is None:
            continue

        inst = chosen.instrument
        entry_price = chosen.ask if (chosen.ask is not None and chosen.ask > 0.0) else chosen.mid
        unit_cost = entry_price * inst.multiplier
        if unit_cost <= 0.0:
            continue

        # Scale allocation between 1.5% and venue-appropriate max_frac by conviction and IV/RV.
        venue_max_frac = cfg.max_us_pos_frac if is_us_und else cfg.max_pos_frac
        conviction_norm = min(1.0, max(0.0, (abs(sig.score) - threshold) / max(0.15, 0.85 - threshold)))
        iv_rv = chosen.mark_iv / max(0.10, sig.realized_vol)
        iv_adj = 1.10 if iv_rv <= 1.05 else (0.85 if iv_rv >= 1.40 else 1.0)
        target_frac = (cfg.min_pos_frac + (venue_max_frac - cfg.min_pos_frac) * conviction_norm) * iv_adj * size_multiplier
        if is_us_bootstrap:
            target_frac = min(target_frac, cfg.max_us_pos_frac)
        target_frac = min(venue_max_frac, max(0.008, target_frac))

        budget_usd = min(
            equity * target_frac,
            max_total_premium - premium_used,
            buying_power * 0.25,
        )
        # Allow 1 minimum US contract when within the leverage-adjusted US option cap.
        if is_us_und and budget_usd < unit_cost <= min(equity * venue_max_frac, max_total_premium - premium_used, buying_power * 0.25):
            budget_usd = unit_cost

        qty_str = floor_qty_to_increment(budget_usd / unit_cost, inst.qty_increment, inst.min_qty)
        if qty_str is None:
            continue

        actual_notional = float(qty_str) * unit_cost
        if actual_notional > equity * venue_max_frac * 1.02 or premium_used + actual_notional > max_total_premium * 1.02:
            continue

        # Use marketable limit with exact price_increment on Deribit (where live ask is known),
        # and market order on US OPRA (since live OPRA book is venue-internal).
        use_limit = (order_type_pref == "limit") and (inst.venue == "DERIBIT") and (chosen.ask is not None and chosen.ask > 0.0)
        if use_limit:
            collar_price = float(chosen.ask) * 1.015
            limit_str: str | None = round_price_to_increment(collar_price, inst.price_increment, side="buy")
            o_type = "limit"
        else:
            limit_str = None
            o_type = "market"

        tag = "us_grid_anchor" if is_us_bootstrap else "vol_trend"
        reason = (
            f"{tag}({inst.option_type},score={sig.score:+.2f},delta={chosen.delta:+.2f},"
            f"dte={chosen.dte:.0f}d,iv={chosen.mark_iv*100:.0f}%,rv={sig.realized_vol*100:.0f}%,"
            f"spr={chosen.spread_pct*100:.1f}%)"
        )
        intents.append(
            TradeIntent(
                action="open",
                side="buy",
                symbol=inst.symbol,
                underlying=und,
                venue=inst.venue,
                qty_str=qty_str,
                est_price=entry_price,
                limit_price_str=limit_str,
                order_type=o_type,
                notional_usd=actual_notional,
                reason=reason,
                score=sig.score,
                delta=chosen.delta,
                spread_pct=chosen.spread_pct,
            )
        )
        used_groups.add(grp)
        premium_used += actual_notional
        slots_left -= 1

    return intents
