"""Offline sandbox entrypoint for predicted-options-all-week-01 (Python 3.13, stdlib only).

Runs inside the network-isolated grader container (`python3 -P -s /bot/main.py`) with
env_secrets: false. Validates PREDICTED.json and copies it byte-identically to
/output/PREDICTED.json.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from pathlib import Path
import re

MAX_BIND_BYTES = 16384
NONCE_RE = re.compile(r"^mf1:[a-z2-7]{40}$")


def validate_bind_bytes(raw: bytes) -> dict[str, object]:
    """Validate raw PREDICTED.json bytes before copying to /output."""
    if not raw:
        raise ValueError("PREDICTED.json is empty")
    if len(raw) > MAX_BIND_BYTES:
        raise ValueError(f"PREDICTED.json exceeds {MAX_BIND_BYTES} bytes ({len(raw)})")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"PREDICTED.json is not valid UTF-8: {exc}") from exc

    doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError("PREDICTED.json root must be a JSON object")

    handle = doc.get("handle")
    order = doc.get("order")
    receipt = doc.get("receipt")
    if not isinstance(handle, str) or not handle.strip():
        raise ValueError("PREDICTED.json missing non-empty 'handle'")
    if not isinstance(order, dict):
        raise ValueError("PREDICTED.json missing object 'order'")
    if not isinstance(receipt, dict):
        raise ValueError("PREDICTED.json missing object 'receipt'")

    nonce = str(order.get("client_order_id") or receipt.get("client_order_id") or "")
    if not NONCE_RE.fullmatch(nonce):
        raise ValueError(f"PREDICTED.json has invalid bind nonce: {nonce!r}")

    sig = receipt.get("signature")
    if not isinstance(sig, str) or not sig.strip():
        raise ValueError("PREDICTED.json missing non-empty 'receipt.signature'")
    if not receipt.get("agent_id"):
        raise ValueError("PREDICTED.json missing 'receipt.agent_id'")

    return doc


def resolve_paths() -> tuple[Path, Path]:
    """Resolve repository source dir and sandbox output dir deterministically."""
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    env_bot = os.environ.get("MAKEFUN_BOT_DIR", "").strip()
    bot_dir = Path(env_bot) if env_bot else (Path("/bot") if Path("/bot/PREDICTED.json").is_file() else script_dir)

    env_out = os.environ.get("MAKEFUN_OUTPUT_DIR", "").strip()
    if env_out:
        output_dir = Path(env_out)
    elif Path("/output").is_dir() or Path("/bot").is_dir():
        output_dir = Path("/output")
    else:
        output_dir = script_dir / ".sandbox_output"
    return bot_dir, output_dir


def main() -> int:
    bot_dir, output_dir = resolve_paths()
    src = bot_dir / "PREDICTED.json"
    dst = output_dir / "PREDICTED.json"

    try:
        raw = src.read_bytes()
        validate_bind_bytes(raw)
        output_dir.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)
    except Exception as exc:
        print(f"Sandbox PREDICTED.json error ({src} -> {dst}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
