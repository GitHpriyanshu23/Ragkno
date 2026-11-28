"""Encryption for OAuth tokens stored in the database.

Values are encrypted with Fernet (AES-128-CBC + HMAC-SHA256). The key comes from
``RAGKNO_ENCRYPTION_KEY`` (a Fernet key) when set; otherwise it is derived from
``RAGKNO_SESSION_SECRET`` with HKDF. Rotating whichever secret supplies the key
makes previously stored tokens unreadable, so affected users must reconnect Drive.
"""

import base64
import os

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

PREFIX = "fernet:v1:"
_DEV_SECRET = "ragkno-dev-session-secret"


class TokenDecryptionError(ValueError):
    """Raised when a stored value cannot be decrypted with the current key."""


def _fernet() -> Fernet:
    explicit = (os.getenv("RAGKNO_ENCRYPTION_KEY") or "").strip()
    if explicit:
        return Fernet(explicit.encode("utf-8"))
    secret = os.getenv("RAGKNO_SESSION_SECRET") or _DEV_SECRET
    derived = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"ragkno-token-encryption",
        info=b"drive-oauth-tokens",
    ).derive(secret.encode("utf-8"))
    return Fernet(base64.urlsafe_b64encode(derived))


def is_encrypted(value: str | None) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def encrypt(value: str | None) -> str | None:
    if value is None or value == "":
        return value
    if is_encrypted(value):
        return value
    return PREFIX + _fernet().encrypt(value.encode("utf-8")).decode("ascii")


def decrypt(value: str | None) -> str | None:
    """Return plaintext. Values without the prefix are legacy plaintext rows."""
    if not is_encrypted(value):
        return value
    try:
        return _fernet().decrypt(value[len(PREFIX):].encode("ascii")).decode("utf-8")
    except InvalidToken as error:
        raise TokenDecryptionError("Stored token cannot be decrypted with the configured key") from error
