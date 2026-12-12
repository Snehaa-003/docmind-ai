"""Authentication dependency designed for seamless local-to-JWT evolution."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_app_settings
from app.core.exceptions import AuthenticationError
from app.db.models import User
from app.db.session import get_db_session


@dataclass(frozen=True)
class CurrentUser:
    """Authenticated principal passed into services and route handlers."""

    id: uuid.UUID
    email: str
    display_name: str


async def ensure_default_user(db: AsyncSession, settings: Settings) -> User:
    """Return or create the local default user for single-user dev mode."""
    stmt = select(User).where(User.email == settings.default_user_email)
    user = (await db.execute(stmt)).scalar_one_or_none()
    if user is None:
        user = User(
            email=settings.default_user_email,
            display_name=settings.default_user_name,
            is_active=True,
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
    return user


async def get_current_user(
    db: Annotated[AsyncSession, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    authorization: Annotated[str | None, Header()] = None,
) -> CurrentUser:
    """
    Resolve the active user.

    When AUTH_ENABLED=false (default for local development), returns the seeded
    local user so workspace ownership checks operate identically to multi-user
    mode. When AUTH_ENABLED=true, validates a Bearer token.
    """
    if not settings.auth_enabled:
        user = await ensure_default_user(db, settings)
        return CurrentUser(id=user.id, email=user.email, display_name=user.display_name)

    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Missing or invalid Bearer authorization header.")

    # Future JWT verification hook (PyJWT / OIDC) goes here.
    raise AuthenticationError("JWT authentication provider is not configured yet.")
