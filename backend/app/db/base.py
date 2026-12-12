"""SQLAlchemy declarative base and dialect-portable column types."""

from sqlalchemy import JSON, BigInteger, Integer
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase


class Base(AsyncAttrs, DeclarativeBase):
    """Base ORM class for all DocMind AI tables."""


# Uses PostgreSQL JSONB in production and standard JSON in SQLite test environments.
JSONBType = JSON().with_variant(JSONB(), "postgresql")

# Uses PostgreSQL BIGSERIAL / BIGINT in production and INTEGER in SQLite tests
# so autoincrement primary keys behave identically across dialects.
BigIntPKType = BigInteger().with_variant(Integer(), "sqlite")
