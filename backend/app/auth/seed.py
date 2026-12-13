"""Create the protected head administrator on first startup."""

from __future__ import annotations

import logging
import os
import secrets
import tempfile

from backend.app.auth import store
from backend.app.auth.models import Role
from backend.app.auth.store import (
    create_user,
    get_user_by_username,
    update_user,
)

logger = logging.getLogger(__name__)

HEAD_ADMIN_USERNAME = "Jadmin"


def _initial_password() -> str:
    supplied = os.environ.get("CLIPAI_ADMIN_PASSWORD")
    if supplied:
        return supplied
    password = secrets.token_urlsafe(24)
    path = store.initial_password_path()
    # Publish a complete, owner-only file before creating the account. A
    # failed write must never leave the operator with an unknown password.
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(password + "\n")
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise
    logger.info("First login password saved to %s. Change it after signing in.", path)
    return password


async def ensure_head_admin() -> None:
    """Create the head admin if missing; no-op otherwise."""
    existing = await get_user_by_username(HEAD_ADMIN_USERNAME)
    if existing is None:
        await create_user(
            HEAD_ADMIN_USERNAME,
            _initial_password(),
            role=Role.ADMIN,
            head_admin=True,
        )
        logger.info("seeded head admin user %r", HEAD_ADMIN_USERNAME)
        return
    # Guarantee role + head_admin flag on every boot, in case the file
    # was manually edited.
    if existing.role != Role.ADMIN or not existing.head_admin or not existing.active:
        # update_user only accepts role / active; head_admin is set on
        # creation and cannot be mutated. If the flag is off on an
        # existing row, re-seed by direct update.
        if not existing.head_admin:
            from backend.app.auth.store import (
                USERS_PATH,
                _atomic_write_json,
                _read_json,
                _users_lock,
            )
            async with _users_lock:
                data = await _read_json(USERS_PATH, {"users": []})
                for u in data.get("users", []):
                    if u["username"].lower() == HEAD_ADMIN_USERNAME.lower():
                        u["head_admin"] = True
                        u["role"] = Role.ADMIN.value
                        u["active"] = True
                await _atomic_write_json(USERS_PATH, data)
        else:
            await update_user(existing.id, role=Role.ADMIN, active=True)
        logger.info("normalized head admin user %r", HEAD_ADMIN_USERNAME)
