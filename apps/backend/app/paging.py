"""Keyset boundaries are positions, never authorization credentials."""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import HTTPException


def _encode(scope: str, created: datetime | None, key: UUID) -> str:
    stamp = created.astimezone(timezone.utc).isoformat() if created else "undated"
    return f"{scope}/{stamp}/{key}"


def boundary(cursor: str | None, scope: str) -> tuple:
    if cursor is None:
        return ()
    try:
        prefix, stamp, key = cursor.split("/")
        row_id = UUID(key)
        if prefix == scope and stamp == "undated" and str(row_id) == key:
            return (row_id,)
        created = datetime.fromisoformat(stamp)
        if (prefix == scope and created.tzinfo is not None
                and _encode(scope, created, row_id) == cursor):
            return created, row_id
    except (ValueError, OverflowError):
        pass
    raise HTTPException(422, "Invalid page cursor")


def seek_sql(alias: str, position: tuple) -> str:
    # PostgreSQL sorts missing dates first in DESC order. Keep dated seeks indexable.
    if not position:
        return ""
    if len(position) == 1:
        return f"AND ({alias}.created_at IS NOT NULL OR {alias}.id < $4) "
    return f"AND ({alias}.created_at,{alias}.id) < ($4,$5) "


def continuation(rows: list, limit: int, scope: str) -> str | None:
    if len(rows) <= limit:
        return None
    row = rows[limit - 1]
    return _encode(scope, row["created_at"], row["id"])
