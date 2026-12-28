"""Market data, option chain matching, and Black-Scholes analytics (Python 3.13 stdlib).

Supports both predicted.gg option venues:
  1. Deribit USDC-settled crypto options (BTC-USD, ETH-USD) traded 24/7.
  2. US listed equity/ETF options on Alpaca OPRA (SPY, QQQ, AAPL) traded during
     regular NYSE session (09:30-16:00 America/New_York, Mon-Fri excl. holidays).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

USER_AGENT = "cascade-vol-desk/1.0"
DERIBIT_PUBLIC_API = "https://www.deribit.com/api/v2/public"
BINANCE_API = "https://api.binance.com/api/v3"
YAHOO_CHART_API = "https://query1.finance.yahoo.com/v8/finance/chart"
NY_TZ = ZoneInfo("America/New_York")

OCC_RE = re.compile(r"^([A-Z]{1,6})(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
DERIBIT_RE = re.compile(r"^(BTC|ETH)_USDC-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:\.\d+)?)-([CP])$")

# NYSE holidays across late 2026 and 2027 (includes Jan 1, 2027 during this race).
NYSE_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2026, 12, 25),
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
        date(2027, 11, 25),
        date(2027, 12, 24),
    }
)


def build_ssl_context() -> ssl.SSLContext:
    """Build a reliable TLS context with macOS /etc/ssl/cert.pem fallback."""
    env_ca = os.environ.get("SSL_CERT_FILE", "").strip()
    if env_ca and Path(env_ca).is_file():
        return ssl.create_default_context(cafile=env_ca)
    mac_pem = Path("/etc/ssl/cert.pem")
    if mac_pem.is_file():
        return ssl.create_default_context(cafile=str(mac_pem))
    return ssl.create_default_context()


def is_occ_symbol(symbol: str) -> bool:
    return bool(OCC_RE.fullmatch(symbol.upper()))


def format_occ_symbol(underlying: str, expiration: date, option_type: str, strike: float) -> str:
    """Build an OCC 21-char standard option symbol, e.g. SPY270115C00740000."""
    root = underlying.upper().strip()
    cp = "C" if option_type.lower().startswith("c") else "P"
    strike_mill = int(round(strike * 1000.0))
    return f"{root}{expiration.strftime('%y%m%d')}{cp}{strike_mill:08d}"


def parse_occ_symbol(symbol: str) -> tuple[str, date, str, float] | None:
    """Parse an OCC option symbol into (underlying, expiration_date, 'call'|'put', strike)."""
    match = OCC_RE.fullmatch(symbol.upper().strip())
    if not match:
        return None
    root, yy, mm, dd, cp, strike_raw = match.groups()
    exp = date(2000 + int(yy), int(mm), int(dd))
    opt_type = "call" if cp == "C" else "put"
    strike = int(strike_raw) / 1000.0
    return root, exp, opt_type, strike


def is_nyse_regular_session(now_utc: datetime | None = None, open_buffer_min: int = 5, close_buffer_min: int = 12) -> bool:
    """Return True if within NYSE regular hours (with optional open/close safety buffers)."""
    now = now_utc or datetime.now(timezone.utc)
    ny = now.astimezone(NY_TZ)
    if ny.weekday() >= 5 or ny.date() in NYSE_HOLIDAYS:
        return False
    minutes = ny.hour * 60 + ny.minute
    open_min = 9 * 60 + 30 + open_buffer_min
    close_min = 16 * 60 - close_buffer_min
    return open_min <= minutes <= close_min


def is_nyse_market_open(now_utc: datetime | None = None) -> bool:
    """Strict 09:30-16:00 ET check without entry buffers (used for exits/monitoring)."""
    return is_nyse_regular_session(now_utc=now_utc, open_buffer_min=0, close_buffer_min=1)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class BSValuation:
    price: float
    delta: float
    gamma: float
    theta_daily: float
    vega: float


def bs_price_and_greeks(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
    option_type: str,
) -> BSValuation:
    """Analytical Black-Scholes fair price and Greeks (stdlib math only)."""
    if spot <= 0.0 or strike <= 0.0:
        return BSValuation(0.0, 0.0, 0.0, 0.0, 0.0)
    is_call = option_type.lower().startswith("c")
    if t_years <= 1e-6 or sigma <= 1e-6:
        intrinsic = max(0.0, spot - strike) if is_call else max(0.0, strike - spot)
        delta = (1.0 if spot > strike else 0.0) if is_call else (-1.0 if strike > spot else 0.0)
        return BSValuation(intrinsic, delta, 0.0, 0.0, 0.0)

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-rate * t_years)
    pdf_d1 = _norm_pdf(d1)

    if is_call:
        nd1 = _norm_cdf(d1)
        nd2 = _norm_cdf(d2)
        price = spot * nd1 - strike * disc * nd2
        delta = nd1
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - rate * strike * disc * nd2
    else:
        n_neg_d1 = _norm_cdf(-d1)
        n_neg_d2 = _norm_cdf(-d2)
        price = strike * disc * n_neg_d2 - spot * n_neg_d1
        delta = -n_neg_d1
        theta_annual = -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + rate * strike * disc * n_neg_d2

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t / 100.0
    return BSValuation(
        price=max(0.0, price),
        delta=delta,
        gamma=gamma,
        theta_daily=theta_annual / 365.0,
        vega=vega,
    )


@dataclass(frozen=True)
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class OptionInstrument:
    symbol: str
    underlying: str
    venue: str
    option_type: str  # "call" or "put"
    strike: float
    expiration: date
    multiplier: float
    min_qty: float
    qty_increment: float
    price_increment: float
    tradable: bool
    close_only: bool
    status: str


@dataclass(frozen=True)
class OptionQuote:
    instrument: OptionInstrument
    underlying_price: float
    bid: float | None
    ask: float | None
    mid: float
    mark_iv: float  # decimal annualized IV, e.g. 0.60 for 60%
    delta: float
    theta_daily: float
    spread_pct: float
    open_interest: float
    volume_24h: float
    dte: float
    quote_source: str  # "deribit" or "bs_model"


class PredictedAPIError(RuntimeError):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(f"HTTP {status_code} ({code}): {message}")


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 18, retries: int = 2) -> Any:
    hdrs = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    ctx = build_ssl_context()
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        req = Request(url, method="GET", headers=hdrs)
        try:
            with urlopen(req, timeout=timeout, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.75 * (attempt + 1))
                last_exc = exc
                continue
            raise RuntimeError(f"GET {url} HTTP {exc.code}: {body}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.75 * (attempt + 1))
                continue
            raise RuntimeError(f"GET {url} network error: {exc}") from exc
    raise RuntimeError(f"GET {url} failed: {last_exc}")


class PredictedClient:
    """Thin stdlib HTTP client for api.predicted.gg (never logs Bearer token)."""

    def __init__(self, base_url: str, api_key: str, timeout: int = 25) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout = timeout
        self._ctx = build_ssl_context()

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": f"Bearer {self._api_key}",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for attempt in range(3):
            req = Request(url, data=data, method=method, headers=headers)
            try:
                with urlopen(req, timeout=self.timeout, context=self._ctx) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                err_code = "http_error"
                err_msg = raw_err[:350]
                try:
                    parsed = json.loads(raw_err)
                    if isinstance(parsed, dict):
                        err_code = str(parsed.get("code") or parsed.get("error") or err_code)
                        err_msg = str(parsed.get("message") or parsed.get("detail") or err_msg)
                except ValueError:
                    pass
                if exc.code in (429, 502, 503, 504) and method == "GET" and attempt < 2:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        wait_s = max(1.0, min(5.0, float(retry_after))) if retry_after else (2.2 if exc.code == 429 else 0.8) * (attempt + 1)
                    except ValueError:
                        wait_s = 2.2 * (attempt + 1)
                    time.sleep(wait_s)
                    continue
                raise PredictedAPIError(exc.code, err_code, err_msg) from exc
            except (URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if method == "GET" and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise RuntimeError(f"{method} {path} network error: {exc}") from exc
        raise RuntimeError(f"{method} {path} failed: {last_err}")

    def get_account(self) -> dict[str, Any]:
        return self._request("GET", "/v1/account")

    def get_positions(self) -> list[dict[str, Any]]:
        res = self._request("GET", "/v1/positions")
        items = res.get("items", [])
        return items if isinstance(items, list) else []

    def get_orders(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        q = f"/v1/orders?limit={limit}"
        if status:
            q += f"&status={quote(status, safe='')}"
        res = self._request("GET", q)
        items = res.get("items", [])
        return items if isinstance(items, list) else []

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/v1/orders/{quote(order_id, safe='')}")

    def place_order(self, order_request: dict[str, Any]) -> dict[str, Any]:
        if order_request.get("asset_class") != "option":
            raise ValueError(f"Safety block: refused non-option order asset_class={order_request.get('asset_class')!r}")
        return self._request("POST", "/v1/orders", payload=order_request)

    def get_instrument(self, symbol: str) -> OptionInstrument | None:
        try:
            raw = self._request("GET", f"/v1/instruments/{quote(symbol, safe='')}")
        except PredictedAPIError as exc:
            if exc.status_code == 404:
                return None
            raise
        return parse_predicted_instrument(raw)

    def list_option_instruments(self, underlying: str, max_pages: int = 3) -> list[OptionInstrument]:
        out: list[OptionInstrument] = []
        cursor: str | None = None
        for _ in range(max_pages):
            q = f"/v1/instruments?asset_class=option&underlying={quote(underlying, safe='')}&limit=500"
            if cursor:
                q += f"&cursor={quote(cursor, safe='')}"
            res = self._request("GET", q)
            for item in res.get("items", []):
                inst = parse_predicted_instrument(item)
                if inst is not None:
                    out.append(inst)
            cursor = res.get("next_cursor")
            if not res.get("has_more") or not cursor:
                break
        return out


def parse_predicted_instrument(raw: dict[str, Any]) -> OptionInstrument | None:
    if not isinstance(raw, dict):
        return None
    if str(raw.get("asset_class") or "") != "option":
        return None
    sym = str(raw.get("symbol") or "").strip()
    exp_s = str(raw.get("expiration") or "").strip()
    if not sym or not exp_s:
        return None
    try:
        exp_d = date.fromisoformat(exp_s[:10])
        strike = float(raw.get("strike") or 0.0)
        mult = float(raw.get("multiplier") or (100.0 if is_occ_symbol(sym) else 1.0))
        min_qty = float(raw.get("min_qty") or (1.0 if is_occ_symbol(sym) else 0.01))
        qty_inc = float(raw.get("qty_increment") or min_qty)
        price_inc = float(raw.get("price_increment") or 0.01)
    except (TypeError, ValueError):
        return None
    if strike <= 0.0:
        return None
    return OptionInstrument(
        symbol=sym,
        underlying=str(raw.get("underlying") or "").strip(),
        venue=str(raw.get("venue") or "").strip().upper(),
        option_type=str(raw.get("option_type") or "").strip().lower(),
        strike=strike,
        expiration=exp_d,
        multiplier=mult,
        min_qty=min_qty,
        qty_increment=qty_inc,
        price_increment=price_inc,
        tradable=bool(raw.get("tradable")),
        close_only=bool(raw.get("close_only")),
        status=str(raw.get("status") or "").strip().lower(),
    )


def fetch_deribit_usdc_option_book() -> dict[str, dict[str, Any]]:
    """Fetch all active Deribit USDC-settled BTC/ETH option quotes in one call."""
    url = f"{DERIBIT_PUBLIC_API}/get_book_summary_by_currency?currency=USDC&kind=option"
    doc = _http_get_json(url)
    rows = doc.get("result", []) if isinstance(doc, dict) else []
    book: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("instrument_name") or "").strip()
        if name.startswith("BTC_USDC-") or name.startswith("ETH_USDC-"):
            book[name] = row
    return book


def fetch_deribit_ticker(symbol: str) -> dict[str, Any]:
    url = f"{DERIBIT_PUBLIC_API}/ticker?instrument_name={quote(symbol, safe='')}"
    doc = _http_get_json(url)
    res = doc.get("result")
    return res if isinstance(res, dict) else {}


def fetch_binance_candles(binance_symbol: str, interval: str = "15m", limit: int = 120) -> list[Candle]:
    url = f"{BINANCE_API}/klines?symbol={quote(binance_symbol, safe='')}&interval={interval}&limit={limit}"
    rows = _http_get_json(url, timeout=12, retries=1)
    candles: list[Candle] = []
    if not isinstance(rows, list):
        return candles
    for row in rows:
        try:
            candles.append(
                Candle(
                    ts=int(row[0]) // 1000,
                    open=float(row[1]),
                    high=float(row[2]),
                    low=float(row[3]),
                    close=float(row[4]),
                    volume=float(row[5]),
                )
            )
        except (IndexError, TypeError, ValueError):
            continue
    return candles


def fetch_yahoo_candles(yahoo_symbol: str, range_str: str = "5d", interval: str = "15m") -> tuple[float | None, list[Candle]]:
    url = f"{YAHOO_CHART_API}/{quote(yahoo_symbol, safe='')}?range={range_str}&interval={interval}"
    doc = _http_get_json(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15, retries=2)
    results = doc.get("chart", {}).get("result") or []
    if not results:
        return None, []
    res = results[0]
    meta = res.get("meta") or {}
    spot = meta.get("regularMarketPrice")
    spot_f = float(spot) if spot is not None and math.isfinite(float(spot)) else None
    timestamps = res.get("timestamp") or []
    quotes = (res.get("indicators", {}).get("quote") or [{}])[0]
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    vols = quotes.get("volume") or []

    candles: list[Candle] = []
    for i, ts in enumerate(timestamps):
        if i >= len(closes) or closes[i] is None:
            continue
        c = float(closes[i])
        o = float(opens[i]) if i < len(opens) and opens[i] is not None else c
        h = float(highs[i]) if i < len(highs) and highs[i] is not None else max(o, c)
        lo = float(lows[i]) if i < len(lows) and lows[i] is not None else min(o, c)
        v = float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0
        if c > 0.0 and math.isfinite(c):
            candles.append(Candle(ts=int(ts), open=o, high=h, low=lo, close=c, volume=v))
    if spot_f is None and candles:
        spot_f = candles[-1].close
    return spot_f, candles


def fetch_underlying_candles(underlying: str) -> tuple[float | None, list[Candle]]:
    """Fetch 15m candles and spot price for BTC-USD, ETH-USD, SPY, QQQ, or AAPL."""
    u = underlying.upper().strip()
    if u in ("BTC-USD", "ETH-USD"):
        binance_sym = "BTCUSDT" if u == "BTC-USD" else "ETHUSDT"
        try:
            candles = fetch_binance_candles(binance_sym, interval="15m", limit=140)
            if len(candles) >= 30:
                return candles[-1].close, candles
        except Exception:
            pass
        return fetch_yahoo_candles(u, range_str="5d", interval="15m")
    return fetch_yahoo_candles(u, range_str="5d", interval="15m")


def fetch_implied_vol_index(underlying: str) -> float:
    """Fetch live US equity volatility benchmark (^VIX for SPY, ^VXN for QQQ/AAPL)."""
    u = underlying.upper().strip()
    idx_sym = "^VIX" if u == "SPY" else "^VXN"
    fallback = 0.18 if u == "SPY" else (0.22 if u == "QQQ" else 0.28)
    try:
        spot, _ = fetch_yahoo_candles(idx_sym, range_str="5d", interval="15m")
        if spot is not None and 5.0 <= spot <= 120.0:
            iv = spot / 100.0
            return iv * 1.15 if u == "AAPL" else iv
    except Exception:
        pass
    return fallback


def compute_dte(expiration: date, now_utc: datetime, is_deribit: bool) -> float:
    """Exact days to expiration (Deribit expires 08:00 UTC; US options 21:00 UTC)."""
    exp_hour = 8 if is_deribit else 21
    exp_dt = datetime(expiration.year, expiration.month, expiration.day, exp_hour, 0, tzinfo=timezone.utc)
    return max(0.0, (exp_dt - now_utc).total_seconds() / 86400.0)


def match_deribit_quotes(
    instruments: list[OptionInstrument],
    deribit_book: dict[str, dict[str, Any]],
    now_utc: datetime | None = None,
    risk_free_rate: float = 0.042,
) -> list[OptionQuote]:
    """Combine predicted.gg tradable Deribit instruments with live Deribit quotes & Greeks."""
    now = now_utc or datetime.now(timezone.utc)
    quotes: list[OptionQuote] = []
    for inst in instruments:
        if inst.venue != "DERIBIT" or not inst.tradable or inst.close_only or inst.status != "active":
            continue
        row = deribit_book.get(inst.symbol)
        if not row:
            continue
        bid = float(row.get("bid_price") or 0.0)
        ask = float(row.get("ask_price") or 0.0)
        mark = float(row.get("mark_price") or 0.0)
        und_p = float(row.get("underlying_price") or 0.0)
        if und_p <= 0.0:
            continue
        if bid > 0.0 and ask > 0.0 and ask >= bid:
            mid = 0.5 * (bid + ask)
            spread_pct = (ask - bid) / mid if mid > 0.0 else 1.0
        elif mark > 0.0:
            mid = mark
            spread_pct = 1.0  # One-sided book: not eligible for fresh entry.
        else:
            continue

        dte = compute_dte(inst.expiration, now, is_deribit=True)
        mark_iv_raw = float(row.get("mark_iv") or 60.0)
        mark_iv = mark_iv_raw / 100.0 if mark_iv_raw > 3.0 else mark_iv_raw
        mark_iv = max(0.10, min(3.0, mark_iv))
        bs = bs_price_and_greeks(
            spot=und_p,
            strike=inst.strike,
            t_years=dte / 365.0,
            rate=risk_free_rate,
            sigma=mark_iv,
            option_type=inst.option_type,
        )
        quotes.append(
            OptionQuote(
                instrument=inst,
                underlying_price=und_p,
                bid=bid if bid > 0.0 else None,
                ask=ask if ask > 0.0 else None,
                mid=mid,
                mark_iv=mark_iv,
                delta=bs.delta,
                theta_daily=bs.theta_daily,
                spread_pct=spread_pct,
                open_interest=float(row.get("open_interest") or 0.0),
                volume_24h=float(row.get("volume") or 0.0),
                dte=dte,
                quote_source="deribit",
            )
        )
    return quotes


def candidate_friday_expirations(now_utc: datetime, min_dte: int = 8, max_dte: int = 38) -> list[date]:
    """Return Friday expiration dates within [min_dte, max_dte] calendar days."""
    today = now_utc.date()
    exps: list[date] = []
    for offset in range(min_dte, max_dte + 1):
        d = today + timedelta(days=offset)
        if d.weekday() == 4 and d not in NYSE_HOLIDAYS:
            exps.append(d)
    return exps


def discover_us_option_quotes(
    client: PredictedClient,
    underlying: str,
    spot: float,
    iv_estimate: float,
    option_types: tuple[str, ...] = ("call", "put"),
    now_utc: datetime | None = None,
    require_tradable: bool = True,
    risk_free_rate: float = 0.042,
) -> list[OptionQuote]:
    """Probe predicted.gg directly for liquid near-ATM/slightly-ITM US OCC contracts."""
    if spot <= 0.0:
        return []
    now = now_utc or datetime.now(timezone.utc)
    exps = candidate_friday_expirations(now, min_dte=10, max_dte=36)
    # Prefer the single deepest monthly third-Friday expiration (10-36 DTE) to keep OPRA spreads tight and API traffic light.
    exps.sort(key=lambda d: (0 if 15 <= d.day <= 21 else 1, abs((d - now.date()).days - 21)))
    exps = exps[:1]

    step = 5.0 if spot >= 200.0 else (2.5 if spot >= 80.0 else 1.0)
    base_strike = round(spot / step) * step
    # Slightly ITM to ATM strikes (delta ~0.45-0.70).
    strike_offsets = (-2, -1, 0, 1, 2)
    strikes = sorted({base_strike + off * step for off in strike_offsets if base_strike + off * step > 0})

    candidates: list[tuple[str, float, BSValuation]] = []
    for exp in exps:
        dte = compute_dte(exp, now, is_deribit=False)
        for opt_type in option_types:
            for strike in strikes:
                # Filter early by analytical delta so we make minimal API lookups.
                bs = bs_price_and_greeks(
                    spot=spot,
                    strike=strike,
                    t_years=dte / 365.0,
                    rate=risk_free_rate,
                    sigma=iv_estimate,
                    option_type=opt_type,
                )
                if not (0.44 <= abs(bs.delta) <= 0.72) or bs.price < 1.50:
                    continue
                occ = format_occ_symbol(underlying, exp, opt_type, strike)
                candidates.append((occ, dte, bs))

    if not candidates:
        return []

    def _lookup(item: tuple[str, float, BSValuation]) -> OptionQuote | None:
        occ, dte, bs = item
        inst = client.get_instrument(occ)
        if inst is None or inst.status != "active" or inst.close_only:
            return None
        if require_tradable and not inst.tradable:
            return None
        # Liquid SPY/QQQ/AAPL ATM-ITM monthly options typically quote ~0.8%-2.5% wide.
        est_spread = 0.012 if underlying.upper() == "SPY" else 0.022
        return OptionQuote(
            instrument=inst,
            underlying_price=spot,
            bid=round(bs.price * (1.0 - est_spread / 2.0), 2),
            ask=round(bs.price * (1.0 + est_spread / 2.0), 2),
            mid=round(bs.price, 2),
            mark_iv=iv_estimate,
            delta=bs.delta,
            theta_daily=bs.theta_daily,
            spread_pct=est_spread,
            open_interest=5000.0 if underlying.upper() == "SPY" else 2000.0,
            volume_24h=1000.0,
            dte=dte,
            quote_source="bs_model",
        )

    quotes: list[OptionQuote] = []
    max_workers = min(2, len(candidates))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_lookup, candidates):
            if res is not None:
                quotes.append(res)
    return quotes
