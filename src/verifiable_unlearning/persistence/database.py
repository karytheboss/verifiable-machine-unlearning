"""Database construction helpers."""

from sqlalchemy import Engine, create_engine, event

from .models import Base


def make_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create an engine and enable SQLite foreign keys when applicable."""
    engine = create_engine(database_url, echo=echo)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection: object, _: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_schema(engine: Engine) -> None:
    """Create the current prototype schema."""
    Base.metadata.create_all(engine)

