"""Generate the Ed25519 key pair used to sign ledger blocks.

    python -m src.blockchain.keys            # creates keys/ledger_private.pem (git-ignored)
                                             # and keys/ledger_public.pem (committed)
Never commit the private key. For GitHub Actions, store its PEM text in the repository secret
LEDGER_PRIVATE_KEY.
"""
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.common import ROOT, load_config


def main() -> None:
    cfg = load_config()["blockchain"]
    sk_fp, pk_fp = ROOT / cfg["private_key_file"], ROOT / cfg["public_key"]
    if sk_fp.exists():
        print(f"{sk_fp} already exists - not overwritten.")
        return
    sk = Ed25519PrivateKey.generate()
    sk_fp.parent.mkdir(parents=True, exist_ok=True)
    sk_fp.write_bytes(sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    pk_fp.write_bytes(sk.public_key().public_bytes(serialization.Encoding.PEM,
                                                   serialization.PublicFormat.SubjectPublicKeyInfo))
    print(f"private key -> {sk_fp} (keep secret, git-ignored)\npublic key  -> {pk_fp} (commit it)")


if __name__ == "__main__":
    main()
