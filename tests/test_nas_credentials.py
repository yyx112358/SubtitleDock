from __future__ import annotations

import json

import pytest

from subtitledock.nas_credentials import (
    NasCredentialError,
    decrypt_bytes,
    encrypt_bytes,
)


def test_encrypt_decrypt_roundtrip_does_not_expose_plaintext():
    passphrase = "correct horse battery staple"
    plaintext = ("用户 alice\n密码 p@ssw0rd-很长很长很长很长很长很长-1234567890\n" * 3).encode(
        "utf-8"
    )
    token = encrypt_bytes(passphrase, plaintext)
    assert isinstance(token, str)
    assert "alice" not in token
    assert "p@ssw0rd" not in token
    decoded = json.loads(token)
    assert decoded["v"] == 1
    assert decoded["kdf"] == "scrypt"
    # Fresh salt/nonce means encrypting the same secret twice differs.
    assert encrypt_bytes(passphrase, plaintext) != token
    assert decrypt_bytes(passphrase, token) == plaintext


def test_wrong_passphrase_and_tampering_are_rejected():
    passphrase = "master-passphrase"
    token = encrypt_bytes(passphrase, b'{"password":"secret"}')
    with pytest.raises(NasCredentialError):
        decrypt_bytes("wrong-passphrase", token)

    document = json.loads(token)
    tags = {
        "ciphertext": ("A" if document["ciphertext"][0] != "A" else "B")
        + document["ciphertext"][1:],
        "tag": ("A" if document["tag"][0] != "A" else "B") + document["tag"][1:],
        "nonce": ("A" if document["nonce"][0] != "A" else "B") + document["nonce"][1:],
        "salt": ("A" if document["salt"][0] != "A" else "B") + document["salt"][1:],
    }
    for field, tampered in tags.items():
        bad = dict(document)
        bad[field] = tampered
        with pytest.raises(NasCredentialError):
            decrypt_bytes(passphrase, json.dumps(bad))


def test_invalid_tokens_are_rejected_without_crashing():
    passphrase = "master-passphrase"
    for token in (
        "",
        "not json",
        "[]",
        json.dumps({"v": 99, "kdf": "scrypt"}),
        json.dumps({"v": 1, "kdf": "scrypt", "n": 3, "r": 8, "p": 1}),
        json.dumps({"v": 1, "kdf": "scrypt", "n": 2**14, "r": 8, "p": 1}),
        "x" * (65 * 1024),
    ):
        with pytest.raises(NasCredentialError):
            decrypt_bytes(passphrase, token)
    valid = json.loads(encrypt_bytes(passphrase, b"secret"))
    valid["n"] = 2**40
    with pytest.raises(NasCredentialError):
        decrypt_bytes(passphrase, json.dumps(valid))
    with pytest.raises(NasCredentialError):
        encrypt_bytes("", b"secret")
