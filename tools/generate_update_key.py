#!/usr/bin/env python3
"""Make the key pair that signs update manifests. Run it once.

  1. Store the PRIVATE key as the repository secret UPDATE_SIGNING_KEY (Settings > Secrets and variables > Actions).
     Do not commit it or paste it anywhere else; whoever has it can publish updates every copy of the app will accept.
  2. Put the PUBLIC key in gui/__init__.py as UPDATE_PUBLIC_KEY and release a version that carries it.

From then on the app refuses any update whose manifest is not signed with the private key. Copies built before the
public key was added still accept unsigned updates, so do this before the app is widely distributed. Needs the
``cryptography`` package (pip install cryptography).
"""
import base64

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main():
    key = Ed25519PrivateKey.generate()
    private = base64.b64encode(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())).decode()
    public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    print(f"UPDATE_SIGNING_KEY (private, a repository secret; keep it out of the repository):\n{private}\n")
    print(f'UPDATE_PUBLIC_KEY (public, goes in gui/__init__.py):\nUPDATE_PUBLIC_KEY = "{public}"')


if __name__ == "__main__":
    main()
