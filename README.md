# Cascade Vol Desk — `predicted-options-all-week-01`

Pure Python 3.13 standard-library options trading entry for make.fun competition `predicted-options-all-week-01`, bound to predicted.gg agent **Cascade Vol Desk** (`@cascade-vol-desk`, `agt_5ajhl6kevkzkdt7dc2yvsowaj4`).

## Architecture

- [`main.py`](main.py) — Offline sandbox entrypoint (`python3 -P -s /bot/main.py`, zero network, zero secrets). Validates `PREDICTED.json` schema, nonce format, size cap, and receipt signature, then copies it byte-identically to `/output/PREDICTED.json`.
- [`bind.py`](bind.py) — Deterministic bind-by-receipt helper computing the `mf1:<40-char base32>` nonce, placing one resting 24/7 far-below-touch `BTC-USD` `$1` limit buy (`qty=0.0001`, `gtc`, never fills), and writing `PREDICTED.json`.
- [`options_feed.py`](options_feed.py) — Zero-dependency market data & analytics module:
  - Queries `api.predicted.gg` (`/v1/account`, `/v1/positions`, `/v1/orders`, `/v1/instruments`) with custom `User-Agent` and macOS CA certificate fallback (`/etc/ssl/cert.pem`).
  - Fetches live Deribit USDC option quotes (`BTC_USDC`, `ETH_USDC`), Binance/Yahoo 15-minute candles, and live `^VIX`/`^VXN` implied volatility benchmarks.
  - Provides analytical Black-Scholes fair value & Greeks (`delta`, `gamma`, `theta`, `vega`), OCC symbol formatting/parsing, and NYSE regular-session calendar checks (including the Jan 1, 2027 holiday).
- [`vol_strategy.py`](vol_strategy.py) — MPPM (`gamma = 10`) volatility & directional options engine:
  - **Leverage-equalized premium sizing**: `1.5%–3.5%` of equity per Deribit crypto option and `<= 2.2%` per US equity option (accounting for ~3x higher notional leverage per premium dollar on SPY/QQQ/AAPL), capped at `10.5%` total open option premium across at most `3` concurrent positions (1 per underlying group: BTC, ETH, US Equity).
  - **Contract quality filter**: `8–38 DTE` (avoids 0DTE theta cliff), `|delta| in [0.45, 0.70]`, live Deribit spread `<= 4.5%` (strictly below predicted.gg's 5% extra-slippage threshold), minimum premium floor, and IV/RV value guard.
  - **NYSE grid alignment**: Automatically schedules at least one liquid US listed option (`SPY`) trade during NYSE regular hours (`09:35–15:48 ET`) when `us_option_fills == 0`, anchoring the signed window on the 252-day NYSE grid.
  - **Asymmetric risk controls**: `-9%` hard option stop-loss (at most `-0.32%` equity per trade), `+14%` take-profit (`+10%` after 8h), trailing profit lock (`+7%` arms `+3%` floor; `+11%` trails `3.5%` under peak), `36h` theta time-stop, `< 3 DTE` roll/exit, and `-0.60%` daily equity circuit breaker.
- [`live_bot.py`](live_bot.py) — Live trading daemon with persistent atomic state (`~/.makefun/bot-state/predicted-options-all-week-01.json`), monotonic `mf1.<commit8>.<n>` order tagging, stale-order cleanup (never touches `mf1:` bind order), and graceful handling of `session_closed`, `volume_cap`, and spread refusals.
- [`test_bot.py`](test_bot.py) — `unittest` suite covering bind nonce determinism, `-P -s` sandbox isolation, Black-Scholes parity, OCC parsing, Deribit matching, tick/qty rounding, MPPM sizing caps, and exit/breaker logic.

## Verification & Usage

```sh
# 1. Run unit tests
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 -m unittest -v test_bot.py

# 2. Verify bind receipt without placing a new order
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 bind.py --verify-only

# 3. Verify sandbox entrypoint with grader flags
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 -P -s main.py

# 4. Dry-run live feed & strategy evaluation (no orders submitted)
SSL_CERT_FILE=/etc/ssl/cert.pem /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 live_bot.py --dry-run --once

# 5. Run live trading loop (reads CT_API_KEY from env or ~/.makefun/predicted-keys.json)
SSL_CERT_FILE=/etc/ssl/cert.pem /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 live_bot.py --commit8 <commit8> --poll-sec 180
```
