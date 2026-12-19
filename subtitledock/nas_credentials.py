"""Authenticated encryption for optionally remembered NAS credentials.

Uses only the standard library so the container needs no new dependency:

* key material is derived with ``scrypt`` (separate encryption and MAC keys)
* the password is XORed with an HMAC-SHA256 counter-mode keystream
* an HMAC-SHA256 tag covers the header, salt, nonce and ciphertext
  (encrypt-then-MAC)

This is a versioned, authenticated format intended for a small local secret.
The caller provides the passphrase (an env key or a generated key file kept
outside the encrypted blob); nothing here touches the filesystem.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
from typing import Any

_VERSION = 1
_KDF_NAME = "scrypt"
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SALT_BYTES = 16
_NONCE_BYTES = 16
_KEY_BYTES = 32
_TAG_BYTES = 32
_AAD_PREFIX = b"subtitledock-nas-credential-v1"
_MAX_TOKEN_BYTES = 64 * 1024


class NasCredentialError(Exception):
    """User-facing credential encryption/decryption failure (never holds secrets)."""


def _b64encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _b64decode(value: object, label: str) -> bytes:
    if not isinstance(value, str):
        raise NasCredentialError(f"凭据格式无效：{label}")
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise NasCredentialError(f"凭据格式无效：{label}") from exc


def _derive_keys(passphrase: str, salt: bytes, n: int, r: int, p: int) -> tuple[bytes, bytes]:
    if not passphrase:
        raise NasCredentialError("未配置加密口令")
    try:
        material = hashlib.scrypt(
            passphrase.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=64 * 1024 * 1024,
            dklen=_KEY_BYTES * 2,
        )
    except (ValueError, MemoryError, OverflowError) as exc:
        raise NasCredentialError("无法派生加密密钥") from exc
    return material[:_KEY_BYTES], material[_KEY_BYTES:]


def _xor_keystream(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    offset = 0
    while offset < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        chunk = data[offset : offset + len(block)]
        for index, byte in enumerate(chunk):
            out[offset + index] = byte ^ block[index]
        offset += len(chunk)
        counter += 1
    return bytes(out)


def _aad(n: int, r: int, p: int) -> bytes:
    return f"subtitledock-nas-credential:v{_VERSION}:{_KDF_NAME}:{n}:{r}:{p}".encode(
        "ascii"
    )


def encrypt_bytes(passphrase: str, plaintext: bytes) -> str:
    """Encrypt ``plaintext`` and return a JSON token (ASCII text)."""
    if not passphrase:
        raise NasCredentialError("未配置加密口令")
    salt = os.urandom(_SALT_BYTES)
    nonce = os.urandom(_NONCE_BYTES)
    enc_key, mac_key = _derive_keys(
        passphrase, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P
    )
    ciphertext = _xor_keystream(enc_key, nonce, plaintext)
    aad = _aad(_SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    tag = hmac.new(
        mac_key,
        aad + b"\x00" + salt + nonce + ciphertext,
        hashlib.sha256,
    ).digest()
    document: dict[str, Any] = {
        "v": _VERSION,
        "kdf": _KDF_NAME,
        "n": _SCRYPT_N,
        "r": _SCRYPT_R,
        "p": _SCRYPT_P,
        "salt": _b64encode(salt),
        "nonce": _b64encode(nonce),
        "ciphertext": _b64encode(ciphertext),
        "tag": _b64encode(tag),
    }
    return json.dumps(document, separators=(",", ":"), ensure_ascii=True)


def decrypt_bytes(passphrase: str, token: str) -> bytes:
    """Authenticate and decrypt a token produced by :func:`encrypt_bytes`."""
    if not isinstance(token, str) or len(token.encode("utf-8")) > _MAX_TOKEN_BYTES:
        raise NasCredentialError("凭据文件过大或格式无效")
    try:
        document = json.loads(token)
    except ValueError as exc:
        raise NasCredentialError("凭据文件不是有效的 JSON") from exc
    if not isinstance(document, dict):
        raise NasCredentialError("凭据文件格式无效")
    if document.get("v") != _VERSION or document.get("kdf") != _KDF_NAME:
        raise NasCredentialError("不支持的凭据文件版本")
    n = document.get("n")
    r = document.get("r")
    p = document.get("p")
    if (
        not isinstance(n, int)
        or not isinstance(r, int)
        or not isinstance(p, int)
        or isinstance(n, bool)
        or isinstance(r, bool)
        or isinstance(p, bool)
        or not (2**12 <= n <= 2**20)
        or not (1 <= r <= 32)
        or not (1 <= p <= 16)
        or n & (n - 1) != 0
    ):
        raise NasCredentialError("凭据文件参数无效")
    salt = _b64decode(document.get("salt"), "salt")
    nonce = _b64decode(document.get("nonce"), "nonce")
    ciphertext = _b64decode(document.get("ciphertext"), "ciphertext")
    tag = _b64decode(document.get("tag"), "tag")
    if len(salt) < 8 or len(nonce) < 8 or len(tag) != _TAG_BYTES:
        raise NasCredentialError("凭据文件格式无效")
    if len(ciphertext) > _MAX_TOKEN_BYTES:
        raise NasCredentialError("凭据文件过大或格式无效")
    enc_key, mac_key = _derive_keys(passphrase, salt, n, r, p)
    expected = hmac.new(
        mac_key,
        _aad(n, r, p) + b"\x00" + salt + nonce + ciphertext,
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(tag, expected):
        raise NasCredentialError("加密口令不正确，或凭据文件已损坏")
    return _xor_keystream(enc_key, nonce, ciphertext)
