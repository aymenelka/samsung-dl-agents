"""Verify the integrity of the ledgers in one command.

    python verify_chain.py                      # verify backtest, replay and live ledgers
    python verify_chain.py --ledger FILE.jsonl  # verify one file
    python verify_chain.py --tamper-demo        # show that a modified block is detected

Checks for every block: its index, the link to the previous block (prev_hash), the SHA-256
hash of its content and its Ed25519 signature (public key: keys/ledger_public.pem).
Compare the printed head hash with the one published in the Git history (ledger/*_LATEST_HASH.txt).
Exit code 0 = all valid, 1 = a problem was found.
"""
from __future__ import annotations

import argparse
import copy
import sys

from src.blockchain.chain import read_blocks, verify_blocks, load_public_key
from src.common import ROOT, load_config


def check(fp, pk) -> bool:
    blocks = read_blocks(fp)
    if not blocks:
        print(f"[ -- ] {fp.relative_to(ROOT)}: no blocks yet")
        return True
    r = verify_blocks(blocks, pk)
    tag = "OK  " if r["ok"] else "FAIL"
    print(f"[{tag}] {fp.relative_to(ROOT)}: {r['n_blocks']} blocks, head hash {r['head_hash']}")
    for e in r["errors"][:10]:
        print("        -", e)
    return r["ok"]


def tamper_demo(fp, pk) -> None:
    blocks = read_blocks(fp)
    if len(blocks) < 3:
        print("Not enough blocks for the demo.")
        return
    i = next((k for k, b in enumerate(blocks) if b["agent_id"] == "ExecutionAgent"
              and b["payload"].get("quantity", 0) > 0), len(blocks) // 2)
    fake = copy.deepcopy(blocks)
    b = fake[i]
    print(f"\nTamper demo on an in-memory copy of {fp.name} (the file is NOT changed).")
    print(f"Original block {i}: {b['action']} quantity={b['quantity']} reason='{b['reason'][:80]}...'")
    b["quantity"] = (b["quantity"] or 0) + 1000
    b["payload"]["quantity"] = b["quantity"]
    print(f"Modified block {i}: quantity -> {b['quantity']}")
    r = verify_blocks(fake, pk)
    print("Verification of the modified copy:", "VALID (unexpected!)" if r["ok"] else "INVALID - detected:")
    for e in r["errors"][:5]:
        print("   -", e)
    from src.blockchain.chain import block_hash
    b["hash"] = block_hash(b)
    r = verify_blocks(fake, pk)
    print("Even after recomputing that block's hash, verification fails:")
    for e in r["errors"][:5]:
        print("   -", e)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger")
    ap.add_argument("--tamper-demo", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    pk = load_public_key(cfg)
    files = [ROOT / a.ledger] if a.ledger else [ROOT / p for p in cfg["blockchain"]["ledgers"].values()]
    ok = all([check(fp, pk) for fp in files])
    if a.tamper_demo:
        tamper_demo(files[0], pk)
    print("\nRESULT:", "all ledgers valid" if ok else "INTEGRITY PROBLEM FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
