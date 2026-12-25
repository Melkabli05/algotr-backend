from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import Connection, Engine

from app.core.settings import get_settings

POOL_SIZE = 10
MAX_OVERFLOW = 20
POOL_RECYCLE_SECONDS = 1800
STATEMENT_TIMEOUT_MS = 30_000


@lru_cache
def engine() -> Engine:
    url = get_settings().database_url
    kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
    if not url.startswith("sqlite"):
        kwargs.update(
            pool_size=POOL_SIZE,
            max_overflow=MAX_OVERFLOW,
            pool_recycle=POOL_RECYCLE_SECONDS,
        )
    if url.startswith("postgresql"):
        kwargs["connect_args"] = {"options": f"-c statement_timeout={STATEMENT_TIMEOUT_MS}"}
    return sa.create_engine(url, **kwargs)


@contextmanager
def transaction() -> Iterator[Connection]:
    """One connection inside one transaction, committed on success and rolled back on error."""
    with engine().begin() as connection:
        yield connection
