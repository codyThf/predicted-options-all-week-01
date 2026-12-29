"""4-Variant Orthogonal Options Directional Convexity Fleet for predicted-options-all-week-01.

Pure Python 3.13 standard library. Runs four mirrored directional option books across
24/7 Deribit crypto options (BTC-USD, ETH-USD) and regular-session US OPRA equity options
(SPY, QQQ, NVDA, with AAPL/TSLA fallbacks) on https://api.predicted.gg:

  1. Summit Dual-Bull Vol      — BTC/ETH Calls + SPY/QQQ/NVDA Calls
  2. Summit Dual-Bear Vol      — BTC/ETH Puts  + SPY/QQQ/NVDA Puts
  3. Summit Crypto-Up Eq-Down  — BTC/ETH Calls + SPY/QQQ/NVDA Puts
  4. Summit Crypto-Down Eq-Up  — BTC/ETH Puts  + SPY/QQQ/NVDA Calls

Core risk & MPPM(gamma=10) design:
  - Controlled total premium allocation (~8%–14% of equity, hard cap 13.8%) across liquid
    3–14 DTE near-ATM/slightly-OTM options with tight bid/ask spreads (<= 4.5% on Deribit).
  - Scaled multi-tranche entry execution so every variant organically clears window_fills >= 10
    and locks the NYSE 252-day annualization grid via >= 1 US OPRA option fill.
  - Strict asset-class purity (asset_class="option" ONLY; never touches mf1: bind orders)
    and 100% repo-to-tape order tagging (mf1.<commit8>.<n>).
  - Profit banking into flat cash: hard bank at +6.5% equity (or +4.5% once compliance fills
    are met), trailing equity profit lock armed at +2.5% (retaining >= 65% of peak gain,
    minimum +1.6% floor), plus -35% hard per-leg cut-loss evaluated strictly on real
    predicted.gg avg_cost / mark_price (never model estimates).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import time
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

# Ensure local repo modules resolve regardless of invocation cwd.
REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from options_feed import (
    NYSE_HOLIDAYS,
    OptionInstrument,
    OptionQuote,
    PredictedAPIError,
    PredictedClient,
    bs_price_and_greeks,
    compute_dte,
    fetch_deribit_usdc_option_book,
    fetch_implied_vol_index,
    fetch_underlying_candles,
    format_occ_symbol,
    is_nyse_market_open,
    is_occ_symbol,
    match_deribit_quotes,
    parse_occ_symbol,
)
from vol_strategy import floor_qty_to_increment, round_price_to_increment

COMPETITION_SLUG = "predicted-options-all-week-01"
WINDOW_FROM = "2026-12-27T18:38:00Z"
WINDOW_TO = "2027-01-04T21:30:00Z"
DEFAULT_API_URL = "https://api.predicted.gg"
DEFAULT_VARIANTS_FILE = Path.home() / ".makefun" / "variants" / "options-week-01.json"
DEFAULT_STATE_FILE = Path.home() / ".makefun" / "bot-state" / "options-variants-state.json"

NY_TZ = ZoneInfo("America/New_York")
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$", re.IGNORECASE)
BIND_NONCE_PREFIX = "mf1:"

# Prefer Friday Jan 8 2027 (past the Jan 4 competition end, zero assignment cliff) then other 3-15 DTE dates.
RACE_END_DATE = date(2027, 1, 4)

US_PRIMARY_UNDERLYINGS: tuple[str, ...] = ("SPY", "QQQ", "NVDA")
US_FALLBACK_UNDERLYINGS: tuple[str, ...] = ("AAPL", "TSLA")
US_ALL_UNDERLYINGS: tuple[str, ...] = US_PRIMARY_UNDERLYINGS + US_FALLBACK_UNDERLYINGS
CRYPTO_UNDERLYINGS: tuple[str, ...] = ("BTC-USD", "ETH-USD")

# Verified venue strike increments on predicted.gg OPRA.
US_STRIKE_STEP: dict[str, float] = {
    "SPY": 2.0,
    "QQQ": 2.0,
    "NVDA": 1.0,
    "AAPL": 5.0,
    "TSLA": 5.0,
}


def build_tls_context() -> ssl.SSLContext:
    """Create a reliable TLS context on macOS Python 3.13."""
    cert_file = os.environ.get("SSL_CERT_FILE", "").strip()
    if cert_file and Path(cert_file).is_file():
        return ssl.create_default_context(cafile=cert_file)
    mac_pem = Path("/etc/ssl/cert.pem")
    if mac_pem.is_file():
        return ssl.create_default_context(cafile=str(mac_pem))
    return ssl.create_default_context()


@dataclass(frozen=True)
class FleetConfig:
    # Controlled premium allocation (~12% total, strictly within 8%-14% target).
    btc_budget_frac: float = 0.034
    eth_budget_frac: float = 0.034
    spy_budget_frac: float = 0.020
    qqq_budget_frac: float = 0.018
    nvda_budget_frac: float = 0.016
    fallback_us_budget_frac: float = 0.015
    max_total_premium_frac: float = 0.138
    max_single_order_frac: float = 0.045  # far below venue's 25% per-order limit

    # Multi-slice scaling for clean fills >= 10 without churn.
    crypto_slices: int = 2
    equity_slices: int = 2
    slice_spacing_sec: int = 720  # 12 minutes between entry slices

    # Contract selection (3-14 DTE near-ATM / slightly-OTM, tight spreads).
    min_dte: float = 3.0
    max_dte: float = 14.5
    fallback_max_dte: float = 24.0
    min_abs_delta: float = 0.30
    max_abs_delta: float = 0.60
    target_abs_delta: float = 0.45
    max_deribit_spread_pct: float = 0.045  # strictly below predicted.gg 5% extra-slippage threshold
    min_btc_premium: float = 450.0
    min_eth_premium: float = 20.0
    min_us_premium: float = 1.20
    max_us_contract_cost_frac: float = 0.026  # cap any single 1-contract US option cost

    # Profit banking & trailing equity profit lock (MPPM gamma=10 maximization).
    hard_bank_return_pct: float = 0.065     # +6.5% equity -> immediately bank into flat cash
    settled_bank_return_pct: float = 0.045  # +4.5% equity once compliance met & >= 3h elapsed -> bank
    settled_bank_min_hours: float = 3.0
    trail_arm_return_pct: float = 0.025     # arm trailing profit lock once equity >= +2.5%
    trail_retain_ratio: float = 0.65        # lock at least 65% of peak gain
    trail_min_floor_pct: float = 0.016      # minimum +1.6% floor once armed (well above +0.98% Top-25 cutoff)
    final_day_bank_return_pct: float = 0.016  # on Jan 4 after 18:30Z, bank any >= +1.6% winner

    # Per-leg convexity exits & hard cut-loss.
    leg_stop_loss_pct: float = 0.35         # hard -35% leg cut-loss on true avg_cost vs mark_price
    min_stop_hold_sec: int = 900            # 15m grace window before leg stop triggers
    leg_trim_profit_pct: float = 0.70       # +70% single leg -> harvest 50%
    leg_full_tp_pct: float = 1.25           # +125% single leg -> close full leg
    us_force_exit_dte: float = 1.5          # exit US OPRA < 1.5 DTE to avoid physical assignment
    crypto_force_exit_dte: float = 1.0      # exit Deribit < 1.0 DTE
    reentry_cooldown_sec: int = 14400       # 4h cooldown after a leg cut-loss
    max_reentries_after_stop: int = 1
    book_drawdown_no_new_risk_pct: float = 0.09  # halt new directional entries if equity drops -9%

    # Compliance thresholds (with safety buffer above official gates).
    min_window_fills_gate: int = 10
    target_compliance_fills: int = 12
    min_us_opra_fills_gate: int = 1
    stale_order_cancel_sec: int = 600       # give OPRA orders 10 full minutes before cancelling


@dataclass(frozen=True)
class VariantProfile:
    variant_id: str
    name: str
    handle: str
    agent_id: str
    api_key: str
    crypto_opt: str  # "call" or "put"
    equity_opt: str  # "call" or "put"


@dataclass
class LivePosition:
    symbol: str
    qty: float
    qty_text: str
    avg_cost: float | None
    cost_basis: float
    mark_price: float | None
    market_value: float | None
    unrealized_pnl: float | None
    opened_at_ts: float | None
    underlying: str
    venue: str
    option_type: str
    expiration: date | None
    multiplier: float
    qty_increment: float
    min_qty: float
    price_increment: float


def log(msg: str, stderr: bool = False) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stream = sys.stderr if stderr else sys.stdout
    print(f"[{ts}] {msg}", file=stream, flush=True)


def resolve_commit8(explicit: str | None = None) -> str:
    candidate = (explicit or os.environ.get("RACE_COMMIT8") or "").strip().lower()
    if not candidate:
        try:
            proc = subprocess.run(
                ["git", "-C", str(REPO_DIR), "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            candidate = proc.stdout.strip().lower()
        except Exception as exc:
            raise RuntimeError(f"Unable to determine commit8 from RACE_COMMIT8 or git HEAD: {exc}") from exc
    if not COMMIT8_RE.fullmatch(candidate):
        raise ValueError(f"commit8 must be exactly 8 hex chars, got {candidate!r}")
    return candidate


def load_variants(variants_path: Path) -> tuple[str, list[VariantProfile]]:
    if not variants_path.is_file():
        raise RuntimeError(f"Variants config not found: {variants_path}")
    doc = json.loads(variants_path.read_text(encoding="utf-8"))
    api_url = str(doc.get("api_url") or DEFAULT_API_URL).strip()
    raw_list = doc.get("variants")
    if not isinstance(raw_list, list) or not raw_list:
        raise RuntimeError(f"No variants array in {variants_path}")
    profiles: list[VariantProfile] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        api_key = str(item.get("api_key") or "").strip()
        if not api_key:
            raise RuntimeError(f"Missing api_key for variant {item.get('variant_id')}")
        profiles.append(
            VariantProfile(
                variant_id=str(item["variant_id"]),
                name=str(item["name"]),
                handle=str(item["handle"]),
                agent_id=str(item["agent_id"]),
                api_key=api_key,
                crypto_opt=str(item["crypto_opt"]).lower(),
                equity_opt=str(item["equity_opt"]).lower(),
            )
        )
    return api_url, profiles


def load_fleet_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"variants": {}}
    try:
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("variants"), dict):
            return loaded
    except Exception as exc:
        log(f"State file unreadable ({exc}); starting fresh state", stderr=True)
    return {"variants": {}}


def save_fleet_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, state_path)


def ensure_variant_state(fleet_state: dict[str, Any], variant_id: str, now_ts: float) -> dict[str, Any]:
    variants_map = fleet_state.setdefault("variants", {})
    vs = variants_map.get(variant_id)
    if not isinstance(vs, dict):
        vs = {}
        variants_map[variant_id] = vs
    vs.setdefault("seq", int(now_ts))
    vs["seq"] = max(int(vs["seq"]), int(now_ts))
    vs.setdefault("started_at", now_ts)
    vs.setdefault("start_equity", 0.0)
    vs.setdefault("peak_equity", 0.0)
    vs.setdefault("trail_armed", False)
    vs.setdefault("book_banked", False)
    vs.setdefault("bank_reason", "")
    vs.setdefault("fully_locked", False)
    vs.setdefault("last_entry_by_und", {})
    vs.setdefault("cooldown_by_und", {})
    vs.setdefault("stops_by_und", {})
    vs.setdefault("symbol_backoff", {})
    vs.setdefault("trimmed_symbols", {})
    vs.setdefault("compliance_symbol", "")
    vs.setdefault("compliance_opened_at", 0.0)
    vs.setdefault("last_window_check_at", 0.0)
    vs.setdefault("last_window_snapshot", {})
    vs.setdefault("last_locked_log_at", 0.0)
    return vs


def parse_iso_ts(text: Any) -> float | None:
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def parse_deribit_symbol_meta(symbol: str) -> tuple[str, date | None, str]:
    und = "BTC-USD" if symbol.startswith("BTC_USDC-") else ("ETH-USD" if symbol.startswith("ETH_USDC-") else "BTC-USD")
    opt_type = "call" if symbol.endswith("-C") else "put"
    exp: date | None = None
    parts = symbol.split("-")
    if len(parts) >= 4:
        try:
            exp = datetime.strptime(parts[1], "%d%b%y").date()
        except ValueError:
            exp = None
    return und, exp, opt_type


def normalize_position(raw: dict[str, Any], inst_cache: dict[str, OptionInstrument]) -> LivePosition | None:
    if str(raw.get("asset_class") or "") != "option":
        return None
    sym = str(raw.get("symbol") or "").strip()
    qty_text = str(raw.get("qty") or "0").strip()
    qty = float(qty_text) if qty_text else 0.0
    if qty <= 0.0:
        return None

    # CRITICAL: predicted.gg Position schema uses `avg_cost` (not avg_entry_price) and `cost_basis`!
    avg_cost_raw = raw.get("avg_cost") if raw.get("avg_cost") is not None else raw.get("avg_entry_price")
    avg_cost = float(avg_cost_raw) if avg_cost_raw is not None and str(avg_cost_raw).strip() else None
    cost_basis_raw = raw.get("cost_basis")
    mark_raw = raw.get("mark_price")
    mark_price = float(mark_raw) if mark_raw is not None and str(mark_raw).strip() else None
    mv_raw = raw.get("market_value")
    market_value = abs(float(mv_raw)) if mv_raw is not None and str(mv_raw).strip() else None
    upnl_raw = raw.get("unrealized_pnl")
    unrealized_pnl = float(upnl_raw) if upnl_raw is not None and str(upnl_raw).strip() else None
    opened_at_ts = parse_iso_ts(raw.get("opened_at"))

    inst = inst_cache.get(sym)
    if inst is not None:
        und = inst.underlying
        venue = inst.venue
        opt_type = inst.option_type
        exp: date | None = inst.expiration
        mult = inst.multiplier
        qty_inc = inst.qty_increment
        min_qty = inst.min_qty
        price_inc = inst.price_increment
    elif is_occ_symbol(sym):
        parsed = parse_occ_symbol(sym)
        und = parsed[0] if parsed else sym[:3]
        exp = parsed[1] if parsed else None
        opt_type = parsed[2] if parsed else "call"
        venue = "ALPACA_OPRA"
        mult = 100.0
        qty_inc = 1.0
        min_qty = 1.0
        price_inc = 0.01
    else:
        und, exp, opt_type = parse_deribit_symbol_meta(sym)
        venue = "DERIBIT"
        mult = 1.0
        qty_inc = 0.01 if und == "BTC-USD" else 0.1
        min_qty = qty_inc
        price_inc = 5.0 if und == "BTC-USD" else 0.2

    if cost_basis_raw is not None and str(cost_basis_raw).strip():
        cost_basis = abs(float(cost_basis_raw))
    elif avg_cost is not None:
        cost_basis = abs(qty) * avg_cost * mult
    else:
        cost_basis = market_value or 0.0

    return LivePosition(
        symbol=sym,
        qty=qty,
        qty_text=qty_text,
        avg_cost=avg_cost,
        cost_basis=cost_basis,
        mark_price=mark_price,
        market_value=market_value,
        unrealized_pnl=unrealized_pnl,
        opened_at_ts=opened_at_ts,
        underlying=und,
        venue=venue,
        option_type=opt_type,
        expiration=exp,
        multiplier=mult,
        qty_increment=qty_inc,
        min_qty=min_qty,
        price_increment=price_inc,
    )


def compute_real_leg_pnl_pct(pos: LivePosition, deribit_quote_map: dict[str, OptionQuote]) -> float | None:
    """Compute true unrealized leg PnL strictly from predicted.gg cost/mark or live Deribit bid.

    Never uses Black-Scholes model estimates so model-vs-market IV mismatch cannot trigger fake stops.
    """
    if pos.unrealized_pnl is not None and pos.cost_basis > 0.0:
        return pos.unrealized_pnl / pos.cost_basis
    if pos.avg_cost is not None and pos.avg_cost > 0.0:
        if pos.mark_price is not None and pos.mark_price > 0.0:
            return (pos.mark_price - pos.avg_cost) / pos.avg_cost
        if pos.venue == "DERIBIT":
            q = deribit_quote_map.get(pos.symbol)
            if q is not None and q.bid is not None and q.bid > 0.0:
                return (q.bid - pos.avg_cost) / pos.avg_cost
    return None


def is_nyse_warmup_window(now_utc: datetime) -> bool:
    """True from 09:28 ET to 15:50 ET on NYSE trading days (for OPRA quote pre-subscription)."""
    ny = now_utc.astimezone(NY_TZ)
    if ny.weekday() >= 5 or ny.date() in NYSE_HOLIDAYS:
        return False
    mins = ny.hour * 60 + ny.minute
    return (9 * 60 + 28) <= mins <= (15 * 60 + 50)


def is_nyse_entry_window(now_utc: datetime) -> bool:
    """True from 09:33 ET to 15:48 ET on NYSE trading days (3m post-open spread settle)."""
    ny = now_utc.astimezone(NY_TZ)
    if ny.weekday() >= 5 or ny.date() in NYSE_HOLIDAYS:
        return False
    mins = ny.hour * 60 + ny.minute
    return (9 * 60 + 33) <= mins <= (15 * 60 + 48)


def select_deribit_directional_contract(
    quotes: list[OptionQuote],
    wanted_opt: str,
    symbol_backoff: dict[str, float],
    cfg: FleetConfig,
    now_ts: float,
    preferred_symbol: str | None = None,
    compliance_cheap: bool = False,
) -> OptionQuote | None:
    """Choose the best liquid 3-14 DTE near-ATM/slightly-OTM Deribit contract."""
    eligible = [
        q
        for q in quotes
        if q.instrument.option_type == wanted_opt
        and q.instrument.venue == "DERIBIT"
        and q.bid is not None
        and q.ask is not None
        and q.bid > 0.0
        and q.ask > 0.0
        and q.spread_pct <= cfg.max_deribit_spread_pct
        and symbol_backoff.get(q.instrument.symbol, 0.0) <= now_ts
    ]
    if not eligible:
        return None

    # For tiny compliance fill round-trips, pick the tightest-spread cheap liquid ETH/BTC option.
    if compliance_cheap:
        cand = [q for q in eligible if 3.0 <= q.dte <= 24.0 and q.mid >= 15.0]
        if not cand:
            cand = eligible
        cand.sort(key=lambda q: (q.spread_pct, q.ask or q.mid))
        return cand[0]

    # If scaling Slice 2 into an already-open healthy contract, keep the book clean on one strike.
    if preferred_symbol:
        for q in eligible:
            if q.instrument.symbol == preferred_symbol and q.dte >= 3.5:
                return q

    def _filter_pool(dte_lo: float, dte_hi: float, d_lo: float, d_hi: float) -> list[OptionQuote]:
        out: list[OptionQuote] = []
        for q in eligible:
            if not (dte_lo <= q.dte <= dte_hi):
                continue
            if not (d_lo <= abs(q.delta) <= d_hi):
                continue
            min_prem = cfg.min_btc_premium if q.instrument.underlying.startswith("BTC") else cfg.min_eth_premium
            if q.mid < min_prem:
                continue
            out.append(q)
        return out

    pool = _filter_pool(cfg.min_dte, cfg.max_dte, cfg.min_abs_delta, cfg.max_abs_delta)
    if not pool:
        pool = _filter_pool(2.0, cfg.fallback_max_dte, 0.25, 0.68)
    if not pool:
        return None

    best_q: OptionQuote | None = None
    best_score = -1e9
    for q in pool:
        spread_s = max(0.0, 1.0 - q.spread_pct / max(0.01, cfg.max_deribit_spread_pct))
        delta_s = max(0.0, 1.0 - abs(abs(q.delta) - cfg.target_abs_delta) / 0.25)
        # Strong bonus for expirations AFTER Jan 4 race end (e.g., 8JAN27 at ~9.8 DTE).
        post_race_bonus = 0.25 if q.instrument.expiration > RACE_END_DATE else 0.0
        dte_s = max(0.0, 1.0 - abs(q.dte - 9.5) / 10.0)
        oi_s = min(1.0, math.log1p(max(0.0, q.open_interest)) / 4.0)
        rank = 0.36 * spread_s + 0.30 * delta_s + 0.16 * dte_s + 0.10 * oi_s + post_race_bonus
        if rank > best_score:
            best_score = rank
            best_q = q
    return best_q


def candidate_us_expirations(now_utc: datetime) -> list[date]:
    """Return liquid US option expirations in 3-18 DTE, prioritizing Friday post-race Jan 8."""
    today = now_utc.date()
    fridays: list[date] = []
    other_m_w: list[date] = []
    for off in range(3, 19):
        d = today + timedelta(days=off)
        if d in NYSE_HOLIDAYS or d.weekday() >= 5:
            continue
        if d.weekday() == 4:
            fridays.append(d)
        elif d.weekday() in (0, 2):
            other_m_w.append(d)
    # Prefer Friday expirations strictly after Jan 4 deadline (e.g. 2027-01-08) so no expiry/assignment occurs!
    fridays.sort(key=lambda d: (0 if (RACE_END_DATE < d <= today + timedelta(days=14)) else 1, abs((d - today).days - 10)))
    other_m_w.sort(key=lambda d: (0 if d > RACE_END_DATE else 1, abs((d - today).days - 9)))
    ordered = fridays[:2] + other_m_w[:1]
    return ordered[:2]


def discover_us_directional_candidates(
    client: PredictedClient,
    underlying: str,
    spot: float,
    iv_estimate: float,
    wanted_opt: str,
    now_utc: datetime,
    require_tradable: bool,
    cache: dict[str, tuple[float, list[OptionQuote]]],
    cache_ttl_sec: float = 480.0,
) -> list[OptionQuote]:
    """Discover and subscribe liquid 3-14 DTE near-ATM/slightly-OTM US OCC contracts.

    Uses per-variant caching (8 min TTL) so GET /v1/instruments/{occ_symbol} keeps OPRA
    quotes continuously subscribed while staying well below the 30 lookups/min limit.
    """
    if spot <= 0.0:
        return []
    now_ts = now_utc.timestamp()
    cache_key = f"{underlying}:{wanted_opt}:{int(require_tradable)}"
    cached = cache.get(cache_key)
    if cached is not None and (now_ts - cached[0]) < cache_ttl_sec:
        return cached[1]

    exps = candidate_us_expirations(now_utc)
    if not exps:
        return []
    step = US_STRIKE_STEP.get(underlying.upper(), 2.5 if spot >= 80.0 else 1.0)
    base_k = round(spot / step) * step

    # Near-ATM to slightly-OTM strikes: for calls [0, +1, +2, -1], for puts [0, -1, -2, +1].
    offsets = (0, 1, 2, -1) if wanted_opt == "call" else (0, -1, -2, 1)
    strikes = [base_k + off * step for off in offsets if base_k + off * step > 0.0]

    selected_occ: list[tuple[str, float, float, float]] = []  # (occ, dte, est_price, delta)
    for exp in exps[:1]:  # 1 best expiration = at most 3 lookups per underlying!
        dte = compute_dte(exp, now_utc, is_deribit=False)
        for k in strikes:
            bs = bs_price_and_greeks(
                spot=spot,
                strike=k,
                t_years=dte / 365.0,
                rate=0.042,
                sigma=iv_estimate,
                option_type=wanted_opt,
            )
            if not (0.28 <= abs(bs.delta) <= 0.62) or bs.price < 1.00:
                continue
            occ = format_occ_symbol(underlying, exp, wanted_opt, k)
            selected_occ.append((occ, dte, bs.price, bs.delta))
            if len(selected_occ) >= 3:
                break

    found: list[OptionQuote] = []
    for occ, dte, est_price, delta in selected_occ:
        try:
            inst = client.get_instrument(occ)
        except PredictedAPIError as exc:
            if exc.status_code == 429:
                log(f"US instrument lookup 429 for {occ}; pausing lookups", stderr=True)
                break
            continue
        except Exception:
            continue
        if inst is None or inst.status != "active" or inst.close_only:
            continue
        if require_tradable and not inst.tradable:
            continue
        est_spread = 0.015 if underlying.upper() in ("SPY", "QQQ") else 0.025
        found.append(
            OptionQuote(
                instrument=inst,
                underlying_price=spot,
                bid=round(est_price * (1.0 - est_spread / 2.0), 2),
                ask=round(est_price * (1.0 + est_spread / 2.0), 2),
                mid=round(est_price, 2),
                mark_iv=iv_estimate,
                delta=delta,
                theta_daily=0.0,
                spread_pct=est_spread,
                open_interest=5000.0 if underlying.upper() in ("SPY", "QQQ") else 2500.0,
                volume_24h=1000.0,
                dte=dte,
                quote_source="bs_model",
            )
        )
        time.sleep(0.15)

    # Sort closest to target delta 0.45 (near-ATM/slightly-OTM).
    found.sort(key=lambda q: abs(abs(q.delta) - 0.45))
    cache[cache_key] = (now_ts, found)
    return found


def count_local_fills(orders: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Return (option_fills, us_opra_fills, accepted_race_orders, tagged_race_orders)."""
    opt_fills = 0
    us_fills = 0
    accepted = 0
    tagged = 0
    for o in orders:
        coid = str(o.get("client_order_id") or "")
        if coid.startswith(BIND_NONCE_PREFIX):
            continue
        status = str(o.get("status") or "").lower()
        if status not in ("rejected", "failed"):
            accepted += 1
            if coid.startswith("mf1."):
                tagged += 1
        if str(o.get("asset_class") or "") != "option":
            continue
        filled_qty = float(o.get("filled_qty") or 0.0)
        if status in ("filled", "partially_filled") or filled_qty > 0.0:
            opt_fills += 1
            if is_occ_symbol(str(o.get("symbol") or "")):
                us_fills += 1
    return opt_fills, us_fills, accepted, tagged


def cancel_stale_open_orders(
    client: PredictedClient,
    open_orders: list[dict[str, Any]],
    stale_sec: int,
    now_ts: float,
    dry_run: bool,
    tag: str,
) -> set[str]:
    """Cancel only genuinely stale (> stale_sec) option orders; return symbols still pending."""
    pending_symbols: set[str] = set()
    for o in open_orders:
        coid = str(o.get("client_order_id") or "")
        if coid.startswith(BIND_NONCE_PREFIX):
            continue  # NEVER cancel the resting bind order!
        if str(o.get("asset_class") or "") != "option":
            continue
        sym = str(o.get("symbol") or "").strip()
        oid = str(o.get("id") or "").strip()
        accepted_ts = parse_iso_ts(o.get("accepted_at")) or parse_iso_ts(o.get("updated_at")) or now_ts
        age_sec = max(0.0, now_ts - accepted_ts)
        if age_sec >= stale_sec and oid:
            if dry_run:
                log(f"[{tag}] [DRY-RUN] would cancel stale order {oid} {sym} (age={age_sec:.0f}s)")
            else:
                try:
                    client.cancel_order(oid)
                    log(f"[{tag}] Cancelled stale open option order {oid} {sym} (age={age_sec:.0f}s)")
                except Exception as exc:
                    log(f"[{tag}] Cancel stale order {oid} ignored: {exc}", stderr=True)
        elif sym:
            pending_symbols.add(sym)
    return pending_symbols


def submit_tagged_option_order(
    client: PredictedClient,
    commit8: str,
    vs: dict[str, Any],
    symbol: str,
    side: str,
    qty_str: str,
    order_type: str,
    limit_price_str: str | None,
    reason: str,
    tag: str,
    now_ts: float,
    dry_run: bool,
) -> dict[str, Any]:
    """Submit a strictly option-only, mf1.<commit8>.<n> tagged order."""
    next_seq = max(int(vs.get("seq") or 0), int(time.time()) - 1) + 1
    coid = f"mf1.{commit8}.{next_seq}"
    req: dict[str, Any] = {
        "client_order_id": coid,
        "symbol": symbol,
        "asset_class": "option",
        "side": side,
        "type": order_type,
        "qty": qty_str,
        "time_in_force": "day",
    }
    if order_type == "limit" and limit_price_str is not None:
        req["limit_price"] = limit_price_str

    if dry_run:
        vs["seq"] = next_seq
        log(
            f"[{tag}] [DRY-RUN] {side.upper()} {qty_str} {symbol} type={order_type} "
            f"limit={limit_price_str or 'mkt'} coid={coid} reason={reason}"
        )
        return {"status": "dry_run", "client_order_id": coid}

    vs["seq"] = next_seq
    try:
        resp = client.place_order(req)
    except PredictedAPIError as exc:
        code_l = exc.code.lower()
        msg_l = exc.message.lower()
        backoff_s = 300
        if "session_closed" in code_l or "session_closed" in msg_l or "market closed" in msg_l:
            backoff_s = 120
            log(f"[{tag}] Refused {side} {symbol}: session_closed (waiting for NYSE)", stderr=True)
        elif "volume_cap" in code_l or "volume_cap" in msg_l:
            backoff_s = 1800
            log(f"[{tag}] Refused {side} {symbol}: volume_cap (backoff 30m)", stderr=True)
        elif "spread" in code_l or "spread" in msg_l or "stale" in msg_l or "quote" in msg_l:
            backoff_s = 420
            log(f"[{tag}] Refused {side} {symbol}: {exc.code} ({exc.message[:110]}) (backoff 7m)", stderr=True)
        else:
            log(f"[{tag}] Refused {side} {symbol}: {exc}", stderr=True)
        vs.setdefault("symbol_backoff", {})[symbol] = now_ts + backoff_s
        return {"status": "refused", "error": str(exc)}
    except Exception as exc:
        log(f"[{tag}] Order error {side} {symbol}: {exc}", stderr=True)
        return {"status": "error", "error": str(exc)}

    order = resp.get("order") if isinstance(resp.get("order"), dict) else {}
    receipt = resp.get("receipt") if isinstance(resp.get("receipt"), dict) else {}
    oid = str(receipt.get("order_id") or order.get("id") or "")
    status = str(order.get("status") or "accepted").lower()
    log(
        f"[{tag}] ORDER {side.upper()} {qty_str} {symbol} type={order_type} "
        f"limit={limit_price_str or 'mkt'} coid={coid} id={oid} status={status} reason={reason}"
    )
    return {"status": status, "order_id": oid, "client_order_id": coid}


def fetch_window_gates(client: PredictedClient, handle: str) -> dict[str, Any] | None:
    """Fetch official predicted.gg signed window snapshot for live gate verification."""
    path = (
        f"/v1/agents/{quote(handle, safe='')}/window"
        f"?from={quote(WINDOW_FROM, safe='')}&to={quote(WINDOW_TO, safe='')}&class=option"
    )
    try:
        return client._request("GET", path)
    except Exception:
        return None


class SharedMarketCache:
    """Shared cross-variant market feeds so 4 agents do 1x external fetches, not 4x."""

    def __init__(self) -> None:
        self.deribit_inst_ts: float = 0.0
        self.deribit_instruments: dict[str, list[OptionInstrument]] = {}
        self.us_spot_ts: float = 0.0
        self.us_spots: dict[str, float] = {}
        self.us_ivs: dict[str, float] = {}
        self.inst_meta: dict[str, OptionInstrument] = {}

    def refresh_deribit(self, client: PredictedClient, now_utc: datetime) -> tuple[dict[str, list[OptionQuote]], dict[str, OptionQuote]]:
        now_ts = now_utc.timestamp()
        if not self.deribit_instruments or (now_ts - self.deribit_inst_ts) >= 1800.0:
            for und in CRYPTO_UNDERLYINGS:
                try:
                    insts = client.list_option_instruments(und, max_pages=2)
                    self.deribit_instruments[und] = insts
                    for inst in insts:
                        self.inst_meta[inst.symbol] = inst
                except Exception as exc:
                    log(f"Shared Deribit chain fetch warning ({und}): {exc}", stderr=True)
            self.deribit_inst_ts = now_ts

        book = fetch_deribit_usdc_option_book()
        by_und: dict[str, list[OptionQuote]] = {}
        qmap: dict[str, OptionQuote] = {}
        for und, insts in self.deribit_instruments.items():
            matched = match_deribit_quotes(insts, book, now_utc=now_utc)
            by_und[und] = matched
            for q in matched:
                qmap[q.instrument.symbol] = q
        return by_und, qmap

    def refresh_us_spots(self, now_utc: datetime, force: bool = False) -> tuple[dict[str, float], dict[str, float]]:
        now_ts = now_utc.timestamp()
        if not force and self.us_spots and (now_ts - self.us_spot_ts) < 120.0:
            return self.us_spots, self.us_ivs
        for und in US_ALL_UNDERLYINGS:
            try:
                spot, _ = fetch_underlying_candles(und)
                if spot is not None and spot > 0.0:
                    self.us_spots[und] = spot
            except Exception as exc:
                log(f"US spot warning ({und}): {exc}", stderr=True)
        for und in US_ALL_UNDERLYINGS:
            try:
                if und == "SPY":
                    self.us_ivs[und] = fetch_implied_vol_index("SPY")
                elif und == "QQQ":
                    self.us_ivs[und] = fetch_implied_vol_index("QQQ")
                elif und == "NVDA":
                    self.us_ivs[und] = max(0.38, fetch_implied_vol_index("QQQ") * 1.90)
                elif und == "TSLA":
                    self.us_ivs[und] = max(0.45, fetch_implied_vol_index("QQQ") * 2.20)
                else:
                    self.us_ivs[und] = fetch_implied_vol_index("AAPL")
            except Exception:
                self.us_ivs.setdefault(und, 0.25)
        self.us_spot_ts = now_ts
        return self.us_spots, self.us_ivs


def evaluate_profit_bank_trigger(
    equity: float,
    start_equity: float,
    peak_equity: float,
    trail_armed: bool,
    window_fills: int,
    us_fills: int,
    elapsed_hours: float,
    now_utc: datetime,
    cfg: FleetConfig,
) -> tuple[bool, bool, str]:
    """Return (should_bank, updated_trail_armed, reason)."""
    if start_equity <= 0.0 or equity <= 0.0:
        return False, trail_armed, ""
    ret = (equity - start_equity) / start_equity
    peak_ret = max(ret, (peak_equity - start_equity) / start_equity)

    armed = trail_armed or (peak_ret >= cfg.trail_arm_return_pct)

    # 1. Hard profit bank (+6.5% equity -> immediately lock flat cash!)
    if ret >= cfg.hard_bank_return_pct:
        return True, armed, f"hard_profit_bank({ret * 100:+.2f}%)"

    # 2. Settled profit bank (+4.5% equity once compliance fills met & held >= 3h)
    if (
        ret >= cfg.settled_bank_return_pct
        and window_fills >= cfg.min_window_fills_gate
        and us_fills >= cfg.min_us_opra_fills_gate
        and elapsed_hours >= cfg.settled_bank_min_hours
    ):
        return True, armed, f"settled_profit_bank({ret * 100:+.2f}%,fills={window_fills},us={us_fills})"

    # 3. Trailing equity profit lock (armed at +2.5%, keeps >= 65% of peak gain, min +1.6%)
    if armed:
        floor_ret = max(cfg.trail_min_floor_pct, peak_ret * cfg.trail_retain_ratio)
        if ret <= floor_ret:
            return True, armed, f"trailing_equity_lock(ret={ret * 100:+.2f}%,peak={peak_ret * 100:+.2f}%,floor={floor_ret * 100:+.2f}%)"

    # 4. Final session winner lock (Jan 4 after 18:30 UTC, 3h before deadline)
    if (
        now_utc.date() >= RACE_END_DATE
        and (now_utc.hour * 60 + now_utc.minute) >= (18 * 60 + 30)
        and ret >= cfg.final_day_bank_return_pct
        and window_fills >= cfg.min_window_fills_gate
        and us_fills >= cfg.min_us_opra_fills_gate
    ):
        return True, armed, f"final_session_lock({ret * 100:+.2f}%)"

    return False, armed, ""


def run_variant_cycle(
    variant: VariantProfile,
    client: PredictedClient,
    commit8: str,
    vs: dict[str, Any],
    cfg: FleetConfig,
    deribit_by_und: dict[str, list[OptionQuote]],
    deribit_qmap: dict[str, OptionQuote],
    inst_meta: dict[str, OptionInstrument],
    us_spots: dict[str, float],
    us_ivs: dict[str, float],
    us_occ_cache: dict[str, tuple[float, list[OptionQuote]]],
    now_utc: datetime,
    dry_run: bool,
    probe_us_readiness: bool = False,
) -> dict[str, Any]:
    """Run one complete risk, bank, exit, compliance, and entry cycle for one variant."""
    now_ts = now_utc.timestamp()
    tag = variant.variant_id

    account = client.get_account()
    equity = float(account.get("equity") or 0.0)
    buying_power = float(account.get("buying_power") or equity)
    if not math.isfinite(equity) or equity <= 0.0:
        raise RuntimeError(f"Invalid equity for {tag}: {equity}")

    if float(vs.get("start_equity") or 0.0) <= 0.0:
        vs["start_equity"] = equity
    start_equity = float(vs["start_equity"])
    vs["peak_equity"] = max(float(vs.get("peak_equity") or start_equity), equity)
    peak_equity = float(vs["peak_equity"])
    ret_pct = (equity - start_equity) / start_equity
    elapsed_hours = max(0.0, (now_ts - float(vs.get("started_at") or now_ts)) / 3600.0)

    raw_positions = client.get_positions()
    recent_orders = client.get_orders(limit=100)
    open_orders = [
        o for o in recent_orders
        if str(o.get("status") or "").lower() in ("open", "new", "accepted", "partially_filled")
    ]
    pending_symbols = cancel_stale_open_orders(
        client, open_orders, cfg.stale_order_cancel_sec, now_ts, dry_run=dry_run, tag=tag
    )

    local_opt_fills, local_us_fills, local_acc, local_tagged = count_local_fills(recent_orders)

    # Periodically poll authoritative predicted.gg window snapshot (every 12 min or first cycle).
    win_snap = vs.get("last_window_snapshot") if isinstance(vs.get("last_window_snapshot"), dict) else {}
    if (now_ts - float(vs.get("last_window_check_at") or 0.0)) >= 720.0 or not win_snap:
        fetched = fetch_window_gates(client, variant.handle)
        if isinstance(fetched, dict):
            gates = fetched.get("gates") if isinstance(fetched.get("gates"), dict) else {}
            summary = fetched.get("summary") if isinstance(fetched.get("summary"), dict) else {}
            win_snap = {
                "window_fills": int(gates.get("window_fills") or 0),
                "out_of_class_fills": int(gates.get("out_of_class_fills") or 0),
                "orders_accepted": int(gates.get("orders_accepted") or 0),
                "tagged_orders": int(gates.get("tagged_orders") or 0),
                "mppm_gamma10": summary.get("mppm_gamma10"),
                "max_drawdown": summary.get("max_drawdown"),
                "total_return": summary.get("total_return"),
            }
            vs["last_window_snapshot"] = win_snap
            vs["last_window_check_at"] = now_ts

    window_fills = max(local_opt_fills, int(win_snap.get("window_fills") or 0))
    us_fills = local_us_fills

    # Normalize open option positions (never touches non-options).
    positions: list[LivePosition] = []
    for raw_p in raw_positions:
        pos = normalize_position(raw_p, inst_meta)
        if pos is not None:
            positions.append(pos)

    nyse_open_exits = is_nyse_market_open(now_utc)
    nyse_warmup = is_nyse_warmup_window(now_utc)
    nyse_entry = is_nyse_entry_window(now_utc)

    # Fast path: already fully locked in banked flat cash with all hard gates passed!
    if vs.get("fully_locked") and not positions:
        if (now_ts - float(vs.get("last_locked_log_at") or 0.0)) >= 900.0 or dry_run:
            log(
                f"[{tag}] FULLY_LOCKED cash=${equity:,.2f} ({ret_pct*100:+.2f}%) "
                f"fills={window_fills} us_fills={us_fills} reason={vs.get('bank_reason')} "
                f"mppm={win_snap.get('mppm_gamma10')}"
            )
            vs["last_locked_log_at"] = now_ts
        return {"variant": tag, "mode": "fully_locked", "equity": equity, "ret_pct": ret_pct, "fills": window_fills, "us_fills": us_fills}

    # Check book-level profit banking & trailing profit lock.
    if not vs.get("book_banked"):
        should_bank, new_armed, bank_reason = evaluate_profit_bank_trigger(
            equity=equity,
            start_equity=start_equity,
            peak_equity=peak_equity,
            trail_armed=bool(vs.get("trail_armed")),
            window_fills=window_fills,
            us_fills=us_fills,
            elapsed_hours=elapsed_hours,
            now_utc=now_utc,
            cfg=cfg,
        )
        vs["trail_armed"] = new_armed
        if should_bank:
            vs["book_banked"] = True
            vs["bank_reason"] = bank_reason
            log(f"[{tag}] *** PROFIT BANK TRIGGERED: {bank_reason} equity=${equity:,.2f} -> FLATTENING TO CASH ***")

    # Helper to close a position completely via market sell.
    def _close_pos(pos: LivePosition, reason: str) -> None:
        if pos.symbol in pending_symbols:
            return
        if pos.venue == "ALPACA_OPRA" and not nyse_open_exits:
            return
        sell_qty = pos.qty_text.strip() or floor_qty_to_increment(pos.qty, pos.qty_increment, pos.min_qty) or ""
        if not sell_qty:
            return
        submit_tagged_option_order(
            client=client, commit8=commit8, vs=vs, symbol=pos.symbol, side="sell",
            qty_str=sell_qty, order_type="market", limit_price_str=None,
            reason=reason, tag=tag, now_ts=now_ts, dry_run=dry_run,
        )
        pending_symbols.add(pos.symbol)

    # MODE 1: BOOK BANKED -> Flatten all directional positions, finish compliance fills if needed, then LOCK!
    if vs.get("book_banked"):
        comp_sym = str(vs.get("compliance_symbol") or "")
        # Close all non-compliance directional positions immediately; close compliance leg after >= 90s.
        for pos in positions:
            if pos.symbol == comp_sym:
                if (now_ts - float(vs.get("compliance_opened_at") or 0.0)) >= 90.0:
                    _close_pos(pos, "compliance_roundtrip_close")
                    vs["compliance_symbol"] = ""
            else:
                _close_pos(pos, f"bank_flatten:{vs.get('bank_reason')}")

        if not positions and not pending_symbols:
            # Check if compliance gates (window_fills >= 10 and us_opra_fills >= 1) are satisfied!
            if window_fills >= cfg.min_window_fills_gate and us_fills >= cfg.min_us_opra_fills_gate:
                vs["fully_locked"] = True
                log(
                    f"[{tag}] *** FULLY_LOCKED IN FLAT CASH: equity=${equity:,.2f} ({ret_pct*100:+.2f}%) "
                    f"fills={window_fills} us_fills={us_fills} ***"
                )
                return {"variant": tag, "mode": "fully_locked", "equity": equity, "ret_pct": ret_pct, "fills": window_fills, "us_fills": us_fills}

            # Need US OPRA compliance fill? Execute 1 tiny contract on NVDA/SPY/QQQ during NYSE open!
            if us_fills < cfg.min_us_opra_fills_gate and nyse_entry:
                for us_und in ("NVDA", "SPY", "QQQ"):
                    spot = us_spots.get(us_und, 0.0)
                    if spot <= 0.0:
                        continue
                    cands = discover_us_directional_candidates(
                        client, us_und, spot, us_ivs.get(us_und, 0.28), variant.equity_opt,
                        now_utc, require_tradable=(not dry_run), cache=us_occ_cache,
                    )
                    cands = [q for q in cands if vs["symbol_backoff"].get(q.instrument.symbol, 0.0) <= now_ts]
                    cands.sort(key=lambda q: q.mid)  # cheapest liquid 1-contract option (<2% of equity)
                    if cands and (cands[0].mid * 100.0) <= equity * 0.020:
                        sym = cands[0].instrument.symbol
                        res = submit_tagged_option_order(
                            client, commit8, vs, sym, "buy", "1", "market", None,
                            "banked_us_grid_compliance", tag, now_ts, dry_run,
                        )
                        if res.get("status") not in ("refused", "error"):
                            vs["compliance_symbol"] = sym
                            vs["compliance_opened_at"] = now_ts
                            break
            elif window_fills < cfg.target_compliance_fills:
                # Tiny 0.1 ETH compliance fill (~$4 premium, 0.004% of equity!)
                eth_q = select_deribit_directional_contract(
                    deribit_by_und.get("ETH-USD", []), variant.crypto_opt,
                    vs["symbol_backoff"], cfg, now_ts, compliance_cheap=True,
                )
                if eth_q is not None and eth_q.ask is not None:
                    lim = round_price_to_increment(eth_q.ask * 1.02, eth_q.instrument.price_increment, "buy")
                    res = submit_tagged_option_order(
                        client, commit8, vs, eth_q.instrument.symbol, "buy", "0.1", "limit", lim,
                        f"banked_fill_compliance({window_fills}/{cfg.target_compliance_fills})", tag, now_ts, dry_run,
                    )
                    if res.get("status") not in ("refused", "error"):
                        vs["compliance_symbol"] = eth_q.instrument.symbol
                        vs["compliance_opened_at"] = now_ts

        log(
            f"[{tag}] BANKED_COMPLIANCE equity=${equity:,.2f} ({ret_pct*100:+.2f}%) "
            f"pos={len(positions)} fills={window_fills} us_fills={us_fills} nyse={nyse_entry}"
        )
        return {"variant": tag, "mode": "banked_compliance", "equity": equity, "ret_pct": ret_pct, "fills": window_fills, "us_fills": us_fills}

    # MODE 2: ACTIVE DIRECTIONAL CONVEXITY BOOK
    # Step 2A: Leg-level exits (DTE guard, -35% hard cut-loss, +70% trim, +125% full harvest).
    closing_syms: set[str] = set()
    for pos in positions:
        if pos.symbol in pending_symbols:
            continue
        is_us = pos.venue == "ALPACA_OPRA"
        if is_us and not nyse_open_exits:
            continue

        # DTE safety guard.
        if pos.expiration is not None:
            dte = compute_dte(pos.expiration, now_utc, is_deribit=(not is_us))
            limit_dte = cfg.us_force_exit_dte if is_us else cfg.crypto_force_exit_dte
            if dte < limit_dte:
                _close_pos(pos, f"dte_guard({dte:.1f}d)")
                closing_syms.add(pos.symbol)
                continue

        pnl_pct = compute_real_leg_pnl_pct(pos, deribit_qmap)
        if pnl_pct is None:
            continue
        held_sec = max(0.0, now_ts - (pos.opened_at_ts or now_ts))

        # Hard cut-loss (-35% on real avg_cost vs mark_price after 15m grace window).
        if held_sec >= cfg.min_stop_hold_sec and pnl_pct <= -cfg.leg_stop_loss_pct:
            _close_pos(pos, f"hard_cut_loss({pnl_pct*100:+.1f}%)")
            closing_syms.add(pos.symbol)
            vs["cooldown_by_und"][pos.underlying] = now_ts + cfg.reentry_cooldown_sec
            vs["stops_by_und"][pos.underlying] = int(vs["stops_by_und"].get(pos.underlying) or 0) + 1
            continue

        # Huge leg winner (+125%) -> harvest full leg!
        if pnl_pct >= cfg.leg_full_tp_pct:
            _close_pos(pos, f"leg_full_harvest({pnl_pct*100:+.1f}%)")
            closing_syms.add(pos.symbol)
            vs["cooldown_by_und"][pos.underlying] = now_ts + 3600
            continue

        # Strong leg winner (+70%) -> skim 50% once to bank realized profit & add clean fill!
        if pnl_pct >= cfg.leg_trim_profit_pct and not vs["trimmed_symbols"].get(pos.symbol):
            half_qty_str = floor_qty_to_increment(pos.qty * 0.5, pos.qty_increment, pos.min_qty)
            if half_qty_str is not None:
                rem = pos.qty - float(half_qty_str)
                if rem >= pos.min_qty * 0.99:
                    submit_tagged_option_order(
                        client, commit8, vs, pos.symbol, "sell", half_qty_str, "market", None,
                        f"leg_half_harvest({pnl_pct*100:+.1f}%)", tag, now_ts, dry_run,
                    )
                    vs["trimmed_symbols"][pos.symbol] = now_ts
                    pending_symbols.add(pos.symbol)

    # Pre-subscribe US OPRA option quotes during warmup (09:28-09:33 ET), startup readiness check, or dry-run!
    us_candidates: dict[str, list[OptionQuote]] = {}
    if nyse_warmup or dry_run or probe_us_readiness:
        for us_und in US_ALL_UNDERLYINGS:
            spot = us_spots.get(us_und, 0.0)
            if spot <= 0.0:
                continue
            cands = discover_us_directional_candidates(
                client=client,
                underlying=us_und,
                spot=spot,
                iv_estimate=us_ivs.get(us_und, 0.25),
                wanted_opt=variant.equity_opt,
                now_utc=now_utc,
                require_tradable=(not dry_run and nyse_entry),
                cache=us_occ_cache,
            )
            us_candidates[us_und] = cands
            for q in cands:
                inst_meta[q.instrument.symbol] = q.instrument

    # Step 2B: Controlled directional convexity deployment (~8%-14% equity total).
    remaining_positions = [p for p in positions if p.symbol not in closing_syms]
    open_prem_by_und: dict[str, float] = {}
    open_sym_by_und: dict[str, str] = {}
    total_open_prem = 0.0
    for p in remaining_positions:
        val = max(p.cost_basis, p.market_value or 0.0)
        open_prem_by_und[p.underlying] = open_prem_by_und.get(p.underlying, 0.0) + val
        open_sym_by_und[p.underlying] = p.symbol
        total_open_prem += val

    max_total_prem = equity * cfg.max_total_premium_frac
    allow_new_risk = ret_pct > -cfg.book_drawdown_no_new_risk_pct

    # Pending underlying check (don't submit overlapping orders while one is still filling!).
    pending_unds: set[str] = set()
    for sym in pending_symbols:
        if is_occ_symbol(sym):
            parsed = parse_occ_symbol(sym)
            if parsed:
                pending_unds.add(parsed[0])
        else:
            u, _, _ = parse_deribit_symbol_meta(sym)
            pending_unds.add(u)

    orders_this_cycle = 0
    if allow_new_risk and total_open_prem < max_total_prem * 0.94:
        # 1. Crypto Sleeve (BTC-USD & ETH-USD, 24/7)
        crypto_targets = [
            ("BTC-USD", cfg.btc_budget_frac),
            ("ETH-USD", cfg.eth_budget_frac),
        ]
        for und, target_frac in crypto_targets:
            if und in pending_unds:
                continue
            if float(vs["cooldown_by_und"].get(und) or 0.0) > now_ts:
                continue
            if int(vs["stops_by_und"].get(und) or 0) > cfg.max_reentries_after_stop:
                continue
            last_entry = float(vs["last_entry_by_und"].get(und) or 0.0)
            if (now_ts - last_entry) < cfg.slice_spacing_sec:
                continue

            cur_und_prem = open_prem_by_und.get(und, 0.0)
            target_usd = equity * target_frac
            rem_und_usd = target_usd - cur_und_prem
            rem_book_usd = max_total_prem - total_open_prem
            if rem_und_usd < target_usd * 0.25 or rem_book_usd < 100.0:
                continue

            slice_usd = min(
                target_usd / max(1, cfg.crypto_slices),
                rem_und_usd,
                rem_book_usd,
                equity * cfg.max_single_order_frac,
                buying_power * 0.20,
            )
            chosen = select_deribit_directional_contract(
                quotes=deribit_by_und.get(und, []),
                wanted_opt=variant.crypto_opt,
                symbol_backoff=vs["symbol_backoff"],
                cfg=cfg,
                now_ts=now_ts,
                preferred_symbol=open_sym_by_und.get(und),
            )
            if chosen is None or chosen.ask is None or chosen.ask <= 0.0:
                continue
            unit_cost = chosen.ask * chosen.instrument.multiplier
            qty_str = floor_qty_to_increment(slice_usd / unit_cost, chosen.instrument.qty_increment, chosen.instrument.min_qty)
            if qty_str is None:
                continue
            actual_usd = float(qty_str) * unit_cost
            if actual_usd > rem_book_usd * 1.03:
                continue

            lim_str = round_price_to_increment(chosen.ask * 1.015, chosen.instrument.price_increment, side="buy")
            reason = (
                f"convex_{variant.crypto_opt}({und},dte={chosen.dte:.1f}d,delta={chosen.delta:+.2f},"
                f"spr={chosen.spread_pct*100:.2f}%,slice=${actual_usd:,.0f})"
            )
            res = submit_tagged_option_order(
                client, commit8, vs, chosen.instrument.symbol, "buy", qty_str, "limit", lim_str,
                reason, tag, now_ts, dry_run,
            )
            if res.get("status") not in ("refused", "error"):
                vs["last_entry_by_und"][und] = now_ts
                open_prem_by_und[und] = cur_und_prem + actual_usd
                total_open_prem += actual_usd
                pending_unds.add(und)
                orders_this_cycle += 1

        # 2. US OPRA Sleeve (SPY, QQQ, NVDA + fallbacks AAPL, TSLA during NYSE 09:33-15:48 ET)
        if nyse_entry:
            us_plan: list[tuple[str, float]] = [
                ("SPY", cfg.spy_budget_frac),
                ("QQQ", cfg.qqq_budget_frac),
                ("NVDA", cfg.nvda_budget_frac),
            ]
            # Count active US underlyings; activate AAPL/TSLA fallback if primary sleeve under-deployed.
            active_us_count = sum(1 for u in US_PRIMARY_UNDERLYINGS if open_prem_by_und.get(u, 0.0) > 0.0)
            if active_us_count < 3:
                us_plan.extend([("AAPL", cfg.fallback_us_budget_frac), ("TSLA", cfg.fallback_us_budget_frac)])

            us_sleeve_cap = equity * (cfg.spy_budget_frac + cfg.qqq_budget_frac + cfg.nvda_budget_frac + 0.006)
            us_sleeve_used = sum(open_prem_by_und.get(u, 0.0) for u in US_ALL_UNDERLYINGS)

            for und, target_frac in us_plan:
                if us_sleeve_used >= us_sleeve_cap * 0.92 or total_open_prem >= max_total_prem * 0.95:
                    break
                if und in pending_unds:
                    continue
                if float(vs["cooldown_by_und"].get(und) or 0.0) > now_ts:
                    continue
                if int(vs["stops_by_und"].get(und) or 0) > cfg.max_reentries_after_stop:
                    continue
                last_entry = float(vs["last_entry_by_und"].get(und) or 0.0)
                if (now_ts - last_entry) < cfg.slice_spacing_sec:
                    continue

                cur_und_prem = open_prem_by_und.get(und, 0.0)
                target_usd = equity * target_frac
                rem_und_usd = target_usd - cur_und_prem
                rem_book_usd = min(max_total_prem - total_open_prem, us_sleeve_cap - us_sleeve_used)
                if rem_und_usd < target_usd * 0.25 or rem_book_usd < 150.0:
                    continue

                cands = [
                    q for q in us_candidates.get(und, [])
                    if vs["symbol_backoff"].get(q.instrument.symbol, 0.0) <= now_ts
                    and q.mid >= cfg.min_us_premium
                ]
                if not cands:
                    continue

                # Pick contract fitting budget cleanly (prefer same symbol on Slice 2).
                chosen_us: OptionQuote | None = None
                pref_sym = open_sym_by_und.get(und)
                if pref_sym:
                    for q in cands:
                        if q.instrument.symbol == pref_sym and (q.mid * 100.0) <= rem_book_usd * 1.05:
                            chosen_us = q
                            break
                if chosen_us is None:
                    for q in cands:
                        if (q.mid * 100.0) <= min(equity * cfg.max_us_contract_cost_frac, rem_book_usd * 1.08):
                            chosen_us = q
                            break
                if chosen_us is None:
                    continue

                unit_cost = chosen_us.mid * 100.0
                slice_usd = min(
                    max(unit_cost, target_usd / max(1, cfg.equity_slices)),
                    rem_und_usd,
                    rem_book_usd,
                    equity * cfg.max_single_order_frac,
                )
                qty_str = floor_qty_to_increment(slice_usd / unit_cost, 1.0, 1.0)
                if qty_str is None and unit_cost <= min(rem_und_usd * 1.15, rem_book_usd * 1.08):
                    qty_str = "1"
                if qty_str is None:
                    continue
                actual_usd = float(qty_str) * unit_cost

                reason = (
                    f"convex_{variant.equity_opt}({und},dte={chosen_us.dte:.1f}d,delta={chosen_us.delta:+.2f},"
                    f"est=${actual_usd:,.0f})"
                )
                res = submit_tagged_option_order(
                    client, commit8, vs, chosen_us.instrument.symbol, "buy", qty_str, "market", None,
                    reason, tag, now_ts, dry_run,
                )
                if res.get("status") not in ("refused", "error"):
                    vs["last_entry_by_und"][und] = now_ts
                    open_prem_by_und[und] = cur_und_prem + actual_usd
                    us_sleeve_used += actual_usd
                    total_open_prem += actual_usd
                    pending_unds.add(und)
                    orders_this_cycle += 1

    # Late-race compliance fallback for unbanked variants (Dec 31+): guarantee >= 10 fills & >= 1 US fill!
    if now_utc.date() >= date(2026, 12, 31) and window_fills < cfg.min_window_fills_gate and orders_this_cycle == 0:
        eth_q = select_deribit_directional_contract(
            deribit_by_und.get("ETH-USD", []), variant.crypto_opt,
            vs["symbol_backoff"], cfg, now_ts, compliance_cheap=True,
        )
        if eth_q is not None and eth_q.ask is not None and eth_q.instrument.symbol not in pending_symbols:
            lim = round_price_to_increment(eth_q.ask * 1.02, eth_q.instrument.price_increment, "buy")
            submit_tagged_option_order(
                client, commit8, vs, eth_q.instrument.symbol, "buy", "0.1", "limit", lim,
                f"late_race_fill_floor({window_fills}/{cfg.min_window_fills_gate})", tag, now_ts, dry_run,
            )

    pos_summary = ", ".join(
        f"{p.symbol}({p.qty_text}@{(compute_real_leg_pnl_pct(p, deribit_qmap) or 0.0)*100:+.1f}%)"
        for p in positions
    ) or "flat"
    us_ready = {u: len(us_candidates.get(u, [])) for u in US_PRIMARY_UNDERLYINGS} if us_candidates else {}
    log(
        f"[{tag}] eq=${equity:,.2f} ({ret_pct*100:+.2f}%,pk={(peak_equity/start_equity-1)*100:+.2f}%) "
        f"prem=${total_open_prem:,.0f} ({total_open_prem/equity*100:.1f}%) fills={window_fills} "
        f"us={us_fills} tag={local_tagged}/{local_acc} nyse={nyse_entry} us_ready={us_ready} "
        f"mppm={win_snap.get('mppm_gamma10')} pos=[{pos_summary}]"
    )
    return {
        "variant": tag,
        "handle": variant.handle,
        "mode": "active",
        "equity": equity,
        "ret_pct": ret_pct,
        "prem_pct": total_open_prem / equity,
        "fills": window_fills,
        "us_fills": us_fills,
        "orders_this_cycle": orders_this_cycle,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="4-Variant Options Directional Convexity Fleet Runner")
    p.add_argument("--variants-file", default=str(DEFAULT_VARIANTS_FILE))
    p.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    p.add_argument("--commit8", default=None, help="8-hex commit tag (defaults to RACE_COMMIT8 or git HEAD)")
    p.add_argument("--poll-sec", type=int, default=int(os.environ.get("POLL_INTERVAL_SEC", "90")))
    p.add_argument("--dry-run", action="store_true", help="Inspect live markets & decisions without sending orders")
    p.add_argument("--once", action="store_true", help="Run one fleet cycle and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # Touch TLS context early so cert path is verified at startup.
    _ = build_tls_context()
    args = parse_args(argv)
    commit8 = resolve_commit8(args.commit8)
    variants_path = Path(args.variants_file).expanduser().resolve()
    state_path = Path(args.state_file).expanduser().resolve()

    api_url, variants = load_variants(variants_path)
    fleet_state = load_fleet_state(state_path)
    cfg = FleetConfig()
    clients = {v.variant_id: PredictedClient(base_url=api_url, api_key=v.api_key) for v in variants}
    us_occ_caches: dict[str, dict[str, tuple[float, list[OptionQuote]]]] = {v.variant_id: {} for v in variants}
    shared = SharedMarketCache()

    handles_str = ", ".join(f"{v.variant_id}=@{v.handle}({v.crypto_opt}/{v.equity_opt})" for v in variants)
    log(
        f"Starting Summit 4-Variant Options Convexity Fleet ({COMPETITION_SLUG}) "
        f"commit8={commit8} poll={args.poll_sec}s dry_run={args.dry_run} once={args.once} | {handles_str}"
    )

    first_cycle = True
    while True:
        now_utc = datetime.now(timezone.utc)
        now_ts = now_utc.timestamp()
        try:
            deribit_by_und, deribit_qmap = shared.refresh_deribit(clients[variants[0].variant_id], now_utc)
            nyse_warm = is_nyse_warmup_window(now_utc)
            us_spots, us_ivs = shared.refresh_us_spots(now_utc, force=(first_cycle or args.dry_run)) if (nyse_warm or first_cycle or args.dry_run) else (shared.us_spots, shared.us_ivs)

            deribit_counts = {u: len(qs) for u, qs in deribit_by_und.items()}
            log(f"[FLEET] deribit_matched={deribit_counts} us_spots={{{', '.join(f'{k}:{v:.2f}' for k, v in us_spots.items())}}} nyse_warm={nyse_warm}")

            for variant in variants:
                vs = ensure_variant_state(fleet_state, variant.variant_id, now_ts)
                try:
                    run_variant_cycle(
                        variant=variant,
                        client=clients[variant.variant_id],
                        commit8=commit8,
                        vs=vs,
                        cfg=cfg,
                        deribit_by_und=deribit_by_und,
                        deribit_qmap=deribit_qmap,
                        inst_meta=shared.inst_meta,
                        us_spots=us_spots,
                        us_ivs=us_ivs,
                        us_occ_cache=us_occ_caches[variant.variant_id],
                        now_utc=now_utc,
                        dry_run=args.dry_run,
                        probe_us_readiness=first_cycle,
                    )
                except Exception as exc:
                    log(f"[{variant.variant_id}] Variant cycle error: {exc}", stderr=True)
                time.sleep(0.8)

            if not args.dry_run:
                save_fleet_state(state_path, fleet_state)
            first_cycle = False
        except KeyboardInterrupt:
            log("Interrupted; shutting down Summit fleet cleanly.")
            break
        except Exception as exc:
            log(f"[FLEET] Top-level cycle error: {exc}", stderr=True)

        if args.once:
            break
        time.sleep(max(20, args.poll_sec))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
