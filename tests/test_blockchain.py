"""Ledger integrity: valid chains verify; any modification, deletion, reordering or forged
signature is detected; invalid blocks are refused before being appended."""
import copy
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.blockchain.chain import BlockError, Ledger, block_hash, read_blocks, verify_blocks


@pytest.fixture
def ledger(tmp_path):
    sk = Ed25519PrivateKey.generate()
    led = Ledger(tmp_path / "l.jsonl", "backtest", sk)
    for i in range(6):
        led.append_event("ForecastAgent", {"decision_id": f"BT-{i}", "date": f"2024-01-0{i + 1}",
                                           "predicted_return": 0.01 * i, "reason": "test"}, {})
    return led, sk


def test_valid_chain(ledger):
    led, sk = ledger
    r = verify_blocks(read_blocks(led.fp), sk.public_key())
    assert r["ok"] and r["n_blocks"] == 6


def test_modified_block_detected(ledger):
    led, sk = ledger
    b = read_blocks(led.fp)
    b[3]["payload"]["predicted_return"] = 0.99
    r = verify_blocks(b, sk.public_key())
    assert not r["ok"] and any("block 3" in e for e in r["errors"])


def test_rehashed_block_detected_by_link_and_signature(ledger):
    led, sk = ledger
    b = read_blocks(led.fp)
    b[2]["reason"] = "edited"
    b[2]["hash"] = block_hash(b[2])           # attacker recomputes the hash
    r = verify_blocks(b, sk.public_key())
    assert not r["ok"]
    assert any("signature" in e for e in r["errors"]) and any("block 3" in e for e in r["errors"])


def test_deleted_and_reordered_blocks_detected(ledger):
    led, sk = ledger
    b = read_blocks(led.fp)
    assert not verify_blocks(b[:2] + b[3:], sk.public_key())["ok"]
    assert not verify_blocks([b[1], b[0]] + b[2:], sk.public_key())["ok"]


def test_wrong_key_detected(ledger):
    led, _ = ledger
    assert not verify_blocks(read_blocks(led.fp), Ed25519PrivateKey.generate().public_key())["ok"]


def test_invalid_block_refused(ledger):
    led, _ = ledger
    bad = copy.deepcopy(led.blocks[-1])
    bad["index"] += 1
    with pytest.raises(BlockError):
        led.validate_new(bad)


def test_reload_continues_chain(ledger):
    led, sk = ledger
    led2 = Ledger(led.fp, "backtest", sk)
    led2.append_event("RiskAgent", {"decision_id": "BT-9", "date": "2024-02-01", "status": "APPROVED",
                                    "order_side": "BUY", "order_quantity": 3, "reason": "ok"}, {})
    assert verify_blocks(read_blocks(led.fp), sk.public_key())["ok"]
