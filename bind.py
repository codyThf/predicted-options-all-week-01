"""Deterministic bind-by-receipt tool for Cascade Vol Desk (predicted-options-all-week-01).

Pure Python 3.13 standard library. Computes the make.fun bind nonce, submits one
24/7 resting far-below-touch limit buy on BTC-USD ($1 limit, qty 0.0001, GTC) that
never fills, verifies the signed receipt, and writes PREDICTED.json at repo root.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_API_URL = "https://api.predicted.gg"
DEFAULT_SLUG = "predicted-options-all-week-01"
DEFAULT_ACCOUNT_ID = "01a2bc6b-70cb-7581-a45c-3c46e5842bd9"
DEFAULT_AGENT_ID = "agt_5ajhl6kevkzkdt7dc2yvsowaj4"
DEFAULT_HANDLE = "cascade-vol-desk"
DEFAULT_KEYS_FILE = Path.home() / ".makefun" / "predicted-keys.json"

USER_AGENT = "cascade-vol-desk-bind/1.0"
NONCE_RE = re.compile(r"^mf1:[a-z2-7]{40}$")
MAX_BIND_BYTES = 16384


def build_ssl_context() -> ssl.SSLContext:
    """Create a TLS context that works cleanly on macOS Python 3.13."""
    cert_file = os.environ.get("SSL_CERT_FILE", "").strip()
    if cert_file and Path(cert_file).is_file():
        return ssl.create_default_context(cafile=cert_file)
    mac_pem = Path("/etc/ssl/cert.pem")
    if mac_pem.is_file():
        return ssl.create_default_context(cafile=str(mac_pem))
    return ssl.create_default_context()


def compute_bind_nonce(slug: str, makefun_account_id: str, agent_id: str) -> str:
    """Return the exact 44-char bind nonce matching ^mf1:[a-z2-7]{40}$."""
    slug_s = slug.strip()
    acct_s = makefun_account_id.strip()
    agent_s = agent_id.strip()
    if not slug_s or not acct_s or not agent_s:
        raise ValueError("slug, makefun_account_id, and agent_id must be non-empty")
    preimage = f"makefun predicted bind v1\n{slug_s}\n{acct_s}\n{agent_s}".encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    b32 = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    nonce = f"mf1:{b32[:40]}"
    if not NONCE_RE.fullmatch(nonce):
        raise ValueError(f"Generated malformed nonce: {nonce}")
    return nonce


def load_api_key(slug: str = DEFAULT_SLUG, keys_file: Path = DEFAULT_KEYS_FILE) -> str:
    """Read predicted.gg Bearer token from CT_API_KEY env or local key file without logging it."""
    env_key = os.environ.get("CT_API_KEY", "").strip()
    if env_key:
        return env_key
    if keys_file.is_file():
        raw = json.loads(keys_file.read_text(encoding="utf-8"))
        entry = raw.get(slug) if isinstance(raw, dict) else None
        if isinstance(entry, dict):
            key = str(entry.get("api_key") or "").strip()
            if key:
                return key
    raise RuntimeError(
        f"Missing CT_API_KEY environment variable and no api_key entry for '{slug}' in {keys_file}"
    )


def validate_bind_document(doc: dict[str, Any], expected_nonce: str | None = None) -> None:
    """Validate structure, size, nonce, and signed receipt of PREDICTED.json."""
    encoded = json.dumps(doc, indent=2).encode("utf-8")
    if len(encoded) > MAX_BIND_BYTES:
        raise ValueError(f"PREDICTED.json exceeds {MAX_BIND_BYTES} bytes ({len(encoded)})")

    handle = doc.get("handle")
    order = doc.get("order")
    receipt = doc.get("receipt")
    if not isinstance(handle, str) or not handle.strip():
        raise ValueError("PREDICTED.json missing non-empty string 'handle'")
    if not isinstance(order, dict):
        raise ValueError("PREDICTED.json missing object 'order'")
    if not isinstance(receipt, dict):
        raise ValueError("PREDICTED.json missing object 'receipt'")

    client_order_id = str(order.get("client_order_id") or receipt.get("client_order_id") or "")
    if not NONCE_RE.fullmatch(client_order_id):
        raise ValueError(f"Invalid bind nonce in order/receipt: {client_order_id!r}")
    if expected_nonce and client_order_id != expected_nonce:
        raise ValueError(f"Nonce mismatch: expected {expected_nonce}, found {client_order_id}")

    signature = receipt.get("signature")
    if not isinstance(signature, str) or not signature.strip():
        raise ValueError("PREDICTED.json receipt missing non-empty 'signature'")
    if not receipt.get("agent_id"):
        raise ValueError("PREDICTED.json receipt missing 'agent_id'")


def post_bind_order(base_url: str, api_key: str, nonce: str) -> dict[str, Any]:
    """Place the 24/7 resting far-below-touch BTC-USD limit buy ($1, qty 0.0001, GTC)."""
    payload = {
        "client_order_id": nonce,
        "symbol": "BTC-USD",
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": "0.0001",
        "limit_price": "1",
        "time_in_force": "gtc",
    }
    url = f"{base_url.rstrip('/')}/v1/orders"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": f"Bearer {api_key}",
        },
    )
    ctx = build_ssl_context()
    try:
        with urlopen(req, timeout=30, context=ctx) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Bind order HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Bind order network error: {exc.reason}") from exc

    if not isinstance(body, dict) or not isinstance(body.get("order"), dict) or not isinstance(body.get("receipt"), dict):
        raise RuntimeError("Unexpected POST /v1/orders payload; expected {order, receipt}")
    return body


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Place bind-by-receipt order and write PREDICTED.json")
    parser.add_argument("--slug", default=os.environ.get("COMPETITION_SLUG", DEFAULT_SLUG))
    parser.add_argument("--account-id", default=os.environ.get("MAKEFUN_ACCOUNT_ID", DEFAULT_ACCOUNT_ID))
    parser.add_argument("--agent-id", default=os.environ.get("PREDICTED_AGENT_ID", DEFAULT_AGENT_ID))
    parser.add_argument("--handle", default=os.environ.get("PREDICTED_AGENT_HANDLE", DEFAULT_HANDLE))
    parser.add_argument(
        "--api-url",
        default=os.environ.get("PREDICTED_API_URL") or os.environ.get("CT_API_URL") or DEFAULT_API_URL,
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "PREDICTED.json"),
        help="Destination path for PREDICTED.json",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing PREDICTED.json without placing an order",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    nonce = compute_bind_nonce(args.slug, args.account_id, args.agent_id)
    out_path = Path(args.out).resolve()

    if args.verify_only:
        if not out_path.is_file():
            print(f"Missing bind file: {out_path}", file=sys.stderr)
            return 1
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        validate_bind_document(doc, expected_nonce=nonce)
        order_id = doc["receipt"].get("order_id") or doc["order"].get("id")
        print(f"Verified {out_path.name}: handle=@{doc['handle']} nonce={nonce} order_id={order_id}")
        return 0

    api_key = load_api_key(slug=args.slug)
    accepted = post_bind_order(args.api_url, api_key, nonce)
    bind_doc = {
        "handle": args.handle,
        "order": accepted["order"],
        "receipt": accepted["receipt"],
    }
    validate_bind_document(bind_doc, expected_nonce=nonce)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(bind_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)

    order_id = bind_doc["receipt"].get("order_id") or bind_doc["order"].get("id")
    print(f"Wrote {out_path.name}: handle=@{args.handle} nonce={nonce} order_id={order_id}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"bind error: {exc}", file=sys.stderr)
        raise SystemExit(1)
