"""Ed25519 signature checking for update manifests (RFC 8032), in plain Python.

The release workflow signs ``update-manifest.json`` with a private key kept in a GitHub secret; the app carries only the
public half (``UPDATE_PUBLIC_KEY`` in ``gui/__init__.py``) and checks the signature before it trusts a single field of
the manifest. This is the RFC's reference verifier: a manifest is a few hundred bytes, so speed does not matter, and
having no dependency keeps the packaged app small. Signing happens in CI (tools/make_update_manifest.py) and uses the
``cryptography`` package there. The tests check this file against that package and against the RFC's own vectors.
"""
from __future__ import annotations

import base64
import binascii
import hashlib

_P = 2 ** 255 - 19
_Q = 2 ** 252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign: int):
    if y >= _P: return None
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0: return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0: x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P != 0: return None
    if (x & 1) != sign: x = _P - x
    return x


def _add(a, b):
    A = (a[1] - a[0]) * (b[1] - b[0]) % _P
    B = (a[1] + a[0]) * (b[1] + b[0]) % _P
    C = 2 * a[3] * b[3] * _D % _P
    D = 2 * a[2] * b[2] % _P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _multiply(scalar: int, point):
    result = (0, 1, 1, 0)
    while scalar > 0:
        if scalar & 1: result = _add(result, point)
        point = _add(point, point)
        scalar >>= 1
    return result


def _same(a, b) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % _P == 0 and (a[1] * b[2] - b[1] * a[2]) % _P == 0


def _decompress(data: bytes):
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


_BASE_Y = 4 * pow(5, _P - 2, _P) % _P
_BASE_X = _recover_x(_BASE_Y, 0)
_BASE = (_BASE_X, _BASE_Y, 1, _BASE_X * _BASE_Y % _P)


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """True only if ``signature`` is a valid Ed25519 signature of ``message`` under ``public_key``."""
    if len(public_key) != 32 or len(signature) != 64: return False
    A = _decompress(public_key)
    R = _decompress(signature[:32])
    if A is None or R is None: return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _Q: return False
    h = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _Q
    return _same(_multiply(s, _BASE), _add(R, _multiply(h, A)))


def decode_base64(text: str) -> bytes | None:
    """Standard base64 (whitespace ignored), or None if the text is not valid."""
    try: return base64.b64decode("".join(text.split()), validate=True)
    except (binascii.Error, ValueError): return None


def verify_base64(public_key: str, message: bytes, signature: str) -> bool:
    """``verify`` with the key and the signature given as base64 text, the way they are stored and published."""
    key, sig = decode_base64(public_key), decode_base64(signature)
    return key is not None and sig is not None and verify(key, message, sig)
