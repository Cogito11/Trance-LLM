#!/usr/bin/env python3
"""Write update-manifest.json (and its signature) for the files in a release folder.

The release workflow runs this on the folder that holds every build's output. The manifest names the version these
builds were made from and, for each kind of install, the file that updates it with its size and SHA-256; the app reads
it from Settings > Check for updates (gui/updates.py). It refuses to describe a release that is missing any of the four
files, so the manifest can never promise an update for a platform whose build did not finish.

Signing: when the environment variable UPDATE_SIGNING_KEY holds the base64 private key made by
tools/generate_update_key.py, ``update-manifest.json.sig`` is written beside it. This needs the ``cryptography``
package (pip install cryptography). The signature is checked here with the app's own verifier before the script finishes.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from gui import APPIMAGE_NAME, APP_VERSION  # noqa: E402
from gui.portable_update import ARCHIVE as PORTABLE_ZIP  # noqa: E402
from gui.updates import MANIFEST_NAME, MANIFEST_SCHEMA, SIGNATURE_NAME  # noqa: E402
from build_deb import package_filename  # noqa: E402
from build_installer import installer_filename  # noqa: E402


def release_files(version: str) -> dict[str, str]:
    """The update file for each kind of install, by the key the app looks it up under."""
    return {"appimage": APPIMAGE_NAME.replace(APP_VERSION, version), "deb": package_filename(version),
            "windows-installer": installer_filename(version), "windows-portable": PORTABLE_ZIP}


def build_manifest(folder: Path, version: str, *, commit: str = "", built: str | None = None) -> dict:
    assets = {}
    for key, name in release_files(version).items():
        path = folder / name
        if not path.is_file(): raise SystemExit(f"{path} is missing, so the manifest would promise an update that cannot be downloaded.")
        digest = hashlib.sha256()
        with open(path, "rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""): digest.update(block)
        assets[key] = {"name": name, "size": path.stat().st_size, "sha256": digest.hexdigest()}
    return {"schema": MANIFEST_SCHEMA, "version": version, "commit": commit,
            "built": built or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "assets": assets}


def sign(raw: bytes, private_key: str) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    key = Ed25519PrivateKey.from_private_bytes(base64.b64decode(private_key))
    signature = base64.b64encode(key.sign(raw)).decode("ascii")
    public = base64.b64encode(key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode("ascii")
    from gui.signing import verify_base64
    assert verify_base64(public, raw, signature), "the signature did not verify with the app's own verifier"
    return signature


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="the folder holding the AppImage, the .deb and the Windows installer")
    parser.add_argument("--version", default=APP_VERSION)
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    options = parser.parse_args()
    manifest = build_manifest(options.folder, options.version, commit=options.commit)
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (options.folder / MANIFEST_NAME).write_bytes(raw)
    print(f"wrote {options.folder / MANIFEST_NAME}")
    private_key = os.environ.get("UPDATE_SIGNING_KEY", "").strip()
    if private_key:
        (options.folder / SIGNATURE_NAME).write_text(sign(raw, private_key) + "\n", encoding="ascii")
        print(f"wrote {options.folder / SIGNATURE_NAME}")
    else:
        print("UPDATE_SIGNING_KEY is not set: the manifest is unsigned (the app then checks SHA-256 only)")


if __name__ == "__main__":
    main()
