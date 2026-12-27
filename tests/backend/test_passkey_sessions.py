"""Use isolated keys and a disposable preview registry."""
import hashlib
import sqlite3
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app import auth, db
from app.config import Settings


@pytest.mark.asyncio
async def test_preview_login_is_checked_on_every_request(tmp_path, monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    settings = Settings(
        auth_public_key=key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode(),
        auth_issuer="fh-f2-preview", auth_audience="fh-local", forge_passkey_dir=tmp_path,
    )
    now = int(time.time())
    token = jwt.encode(dict(iss=settings.auth_issuer, aud="fh-local", sub="one",
                            iat=now, exp=now+3600, jti="a"), key, algorithm="RS256")
    credential = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    principal = auth.verify_token(token, settings)
    calls = []

    async def consume(owner):
        calls.append(owner)
        return True

    monkeypatch.setattr(db, "consume_rate_limit", consume)
    path = tmp_path / "accounts.sqlite"
    with pytest.raises(HTTPException) as error:
        await auth.require_user(credential, settings)
    assert error.value.status_code == 503 and not path.exists()
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.executescript("""
            CREATE TABLE accounts(subject, user_id, suspended);
            CREATE TABLE logins(subject, digest, expires);
            INSERT INTO accounts VALUES ('one','wrong',0);
        """)
        conn.execute("INSERT INTO logins VALUES ('one',?,?)",
                     (hashlib.sha256(token.encode()).hexdigest(), now+3600))
        for sql in ("SELECT 1", "UPDATE accounts SET suspended=1",
                    "UPDATE logins SET expires=unixepoch()", "DELETE FROM logins"):
            conn.execute(sql)
            with pytest.raises(HTTPException) as error:
                await auth.require_user(credential, settings)
            assert error.value.status_code == 401
            conn.execute("UPDATE accounts SET suspended=0, user_id=?", (principal.user_id,))
            conn.execute("UPDATE logins SET expires=?", (now+3600,))
            if sql != "DELETE FROM logins":
                assert await auth.require_user(credential, settings) == principal
        assert calls == [principal.user_id] * 3
    finally:
        conn.close()
    with pytest.raises(ValueError, match="loopback"):
        auth.validate_auth_configuration(settings.model_copy(update={"environment": "production"}))
