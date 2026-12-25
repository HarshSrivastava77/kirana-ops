import asyncio
from collections.abc import Awaitable, Callable
from functools import lru_cache
from time import monotonic
from typing import TypeVar

import psycopg
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from kirana.config import Settings, get_settings
from kirana.db.schema import Base

T = TypeVar("T")


class DatabaseStartupError(RuntimeError):
    pass


def create_db_engine(settings: Settings) -> Engine:
    url = make_url(settings.database_url.get_secret_value())
    if url.get_backend_name() == "postgresql":
        return create_engine(
            url.set(drivername="postgresql+psycopg"),
            pool_pre_ping=True,
            pool_size=3,
            max_overflow=2,
            pool_recycle=300,
            connect_args={"connect_timeout": 3},
        )
    return create_engine(url, pool_pre_ping=True, pool_recycle=300)


async def retry_startup(operation: Callable[[], Awaitable[T]], deadline_seconds: float = 30) -> T:
    deadline = monotonic() + deadline_seconds
    while (remaining := deadline - monotonic()) > 0:
        try:
            return await asyncio.wait_for(operation(), timeout=remaining)
        except (OperationalError, psycopg.OperationalError, TimeoutError):
            remaining = deadline - monotonic()
            if remaining > 0:
                await asyncio.sleep(min(1, remaining))
    raise DatabaseStartupError("Database startup timed out") from None


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_db_engine(get_settings())


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def init_db(engine: Engine | None = None) -> None:
    Base.metadata.create_all(engine if engine is not None else get_engine())
