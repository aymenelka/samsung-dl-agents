"""A simple private blockchain: SHA-256 linked, Ed25519-signed blocks stored as JSON lines.

* `hash`      = SHA-256 of the canonical JSON of every block field except `hash` and `signature`.
* `prev_hash` = hash of the previous block (the genesis block uses 64 zeros).
* `signature` = Ed25519 signature of the hash (private key kept outside the repository).
A block is validated (index, link, hash, signature, required fields) BEFORE it is appended.

Limit: the chain proves that recorded decisions were not modified or removed after the fact
(and who signed them). It does NOT prove that forecasts are accurate or profitable.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from src.common import ROOT

GENESIS_PREV = "0" * 64
SEOUL = ZoneInfo("Asia/Seoul")
REQUIRED = ["index", "timestamp_utc", "timestamp_seoul", "mode", "decision_id", "agent_id",
            "trading_date", "action", "reason", "payload", "prev_hash", "hash", "signature"]


# ------------------------------------------------------------------------------ keys
def load_private_key(cfg: dict) -> Ed25519PrivateKey:
    pem = os.environ.get("LEDGER_PRIVATE_KEY")
    if pem:
        data = pem.encode() if "BEGIN" in pem else base64.b64decode(pem)
    else:
        fp = ROOT / cfg["blockchain"]["private_key_file"]
        if not fp.exists():
            raise FileNotFoundError(f"Private key not found: set LEDGER_PRIVATE_KEY or create {fp} "
                                    "with `python -m src.blockchain.keys`")
        data = fp.read_bytes()
    return serialization.load_pem_private_key(data, password=None)


def load_public_key(cfg: dict) -> Ed25519PublicKey:
    return serialization.load_pem_public_key((ROOT / cfg["blockchain"]["public_key"]).read_bytes())


# ------------------------------------------------------------------------------ hashing
def canonical(block: dict) -> bytes:
    body = {k: v for k, v in block.items() if k not in ("hash", "signature")}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=str).encode()


def block_hash(block: dict) -> str:
    return hashlib.sha256(canonical(block)).hexdigest()


def _clean(o):
    """Make a payload JSON-stable (floats rounded, numpy -> python)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float):
        return round(o, 8) if o == o else None
    return o


class BlockError(ValueError):
    pass


class Ledger:
    def __init__(self, fp: str | Path, mode: str, private_key: Ed25519PrivateKey | None = None,
                 public_key: Ed25519PublicKey | None = None):
        self.fp = Path(fp) if Path(fp).is_absolute() else ROOT / fp
        self.fp.parent.mkdir(parents=True, exist_ok=True)
        self.mode, self.sk = mode, private_key
        self.pk = public_key or (private_key.public_key() if private_key else None)
        self.blocks = read_blocks(self.fp)

    @property
    def last_hash(self) -> str:
        return self.blocks[-1]["hash"] if self.blocks else GENESIS_PREV

    def append_event(self, agent_id: str, payload: dict, context: dict) -> dict:
        now = datetime.now(timezone.utc)
        p = _clean(payload)
        exec_block = agent_id == "ExecutionAgent"
        block = {
            "index": len(self.blocks),
            "timestamp_utc": now.isoformat(timespec="seconds"),
            "timestamp_seoul": now.astimezone(SEOUL).isoformat(timespec="seconds"),
            "mode": self.mode,
            "run_label": context.get("run_label", self.mode),
            "decision_id": p.get("decision_id"),
            "agent_id": agent_id,
            "trading_date": p.get("decision_date", p.get("date")),
            "fill_date": p.get("fill_date") if exec_block else None,
            "action": _action(agent_id, p),
            "quantity": p.get("quantity", p.get("order_quantity")),
            "price_krw": p.get("fill_price") if exec_block else context.get("close"),
            "costs_krw": (round(p["commission"] + p["tax"] + p["slippage_cost"], 2) if exec_block else None),
            "portfolio_before": p.get("portfolio_before", context.get("portfolio")),
            "portfolio_after": p.get("portfolio_after", context.get("portfolio")),
            "forecast_used": context.get("forecast"),
            "signal": context.get("signal"),
            "reason": p.get("reason", ""),
            "payload": p,
            "model_version": context.get("model_version"),
            "config_version": context.get("config_version"),
            "prev_hash": self.last_hash,
        }
        block = _clean(block)
        block["hash"] = block_hash(block)
        block["signature"] = (base64.b64encode(self.sk.sign(bytes.fromhex(block["hash"]))).decode()
                              if self.sk else None)
        self.validate_new(block)
        with open(self.fp, "a", encoding="utf-8") as f:
            f.write(json.dumps(block, ensure_ascii=False, sort_keys=True) + "\n")
        self.blocks.append(block)
        return block

    def validate_new(self, block: dict) -> None:
        """Validation step before a block is accepted."""
        missing = [k for k in REQUIRED if k not in block]
        if missing:
            raise BlockError(f"missing fields {missing}")
        if block["index"] != len(self.blocks):
            raise BlockError("bad index")
        if block["prev_hash"] != self.last_hash:
            raise BlockError("prev_hash does not match the chain head")
        if block_hash(block) != block["hash"]:
            raise BlockError("hash mismatch")
        if self.pk is not None:
            _verify_sig(self.pk, block)


def _action(agent_id: str, p: dict) -> str:
    if agent_id == "ForecastAgent":
        return f"FORECAST {p['predicted_return'] * 100:+.2f}%"
    if agent_id == "StrategyAgent":
        return f"SIGNAL {p['signal']}"
    if agent_id == "RiskAgent":
        return f"{p['status']} {p['order_side']}".strip()
    if agent_id == "ExecutionAgent":
        return f"{p['status']} {p['side']}".strip()
    return agent_id


def _verify_sig(pk: Ed25519PublicKey, block: dict) -> None:
    if not block.get("signature"):
        raise BlockError(f"block {block['index']} is not signed")
    try:
        pk.verify(base64.b64decode(block["signature"]), bytes.fromhex(block["hash"]))
    except Exception as e:  # cryptography raises InvalidSignature
        raise BlockError(f"block {block['index']}: invalid signature") from e


def read_blocks(fp: Path) -> list[dict]:
    if not Path(fp).exists():
        return []
    with open(fp, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_blocks(blocks: list[dict], pk: Ed25519PublicKey | None) -> dict:
    """Full chain check. Returns {'ok': bool, 'n_blocks', 'errors': [...], 'head_hash'}."""
    errors, prev = [], GENESIS_PREV
    for i, b in enumerate(blocks):
        if b.get("index") != i:
            errors.append(f"block {i}: index field is {b.get('index')}")
        if b.get("prev_hash") != prev:
            errors.append(f"block {i}: prev_hash does not link to block {i - 1}")
        h = block_hash(b)
        if h != b.get("hash"):
            errors.append(f"block {i}: content was modified (hash mismatch)")
        if pk is not None:
            try:
                _verify_sig(pk, b)
            except BlockError as e:
                errors.append(str(e))
        prev = b.get("hash")
    return {"ok": not errors, "n_blocks": len(blocks), "errors": errors,
            "head_hash": blocks[-1]["hash"] if blocks else None}
