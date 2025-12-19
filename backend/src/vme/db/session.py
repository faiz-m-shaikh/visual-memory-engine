"""Engine setup, schema versioning and session scopes."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event, text
from sqlalchemy.orm import Session

from vme.db.models import Base


def _add_items(connection: Connection) -> None:
    connection.execute(
        text(
            """CREATE TABLE items (
                id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
                media_id INTEGER NOT NULL REFERENCES media (id) ON DELETE CASCADE,
                label VARCHAR(64) NOT NULL,
                confidence DOUBLE NOT NULL,
                certainty DOUBLE NOT NULL,
                alternatives JSON NOT NULL,
                first_ms INTEGER NOT NULL,
                last_ms INTEGER NOT NULL,
                segments JSON NOT NULL,
                cover_frame_id INTEGER REFERENCES frames (id) ON DELETE SET NULL,
                cover_box JSON NOT NULL,
                name VARCHAR(120),
                note VARCHAR(1000),
                value DOUBLE,
                dismissed BOOLEAN NOT NULL
            )"""
        )
    )
    connection.execute(text("CREATE INDEX ix_items_media_id ON items (media_id)"))
    connection.execute(
        text(
            "ALTER TABLE detections ADD COLUMN item_id INTEGER "
            "REFERENCES items (id) ON DELETE SET NULL"
        )
    )
    connection.execute(
        text("ALTER TABLE detections ADD COLUMN featured BOOLEAN DEFAULT 1 NOT NULL")
    )
    connection.execute(text("CREATE INDEX ix_detections_item_id ON detections (item_id)"))


def _add_things(connection: Connection) -> None:
    for statement in (
        """CREATE TABLE things (
            id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
            name VARCHAR(120), note VARCHAR(1000), value DOUBLE, created_at DATETIME NOT NULL
        )""",
        # Every item so far becomes a thing of its own, under the same number.
        """INSERT INTO things (id, name, note, value, created_at)
            SELECT id, name, note, value, CURRENT_TIMESTAMP FROM items WHERE NOT dismissed""",
        "ALTER TABLE items ADD COLUMN thing_id INTEGER REFERENCES things (id) ON DELETE SET NULL",
        "UPDATE items SET thing_id = id WHERE NOT dismissed",
        "ALTER TABLE items DROP COLUMN name",
        "ALTER TABLE items DROP COLUMN note",
        "ALTER TABLE items DROP COLUMN value",
        "CREATE INDEX ix_items_thing_id ON items (thing_id)",
        "ALTER TABLE media ADD COLUMN place VARCHAR(80)",
        "ALTER TABLE media ADD COLUMN remembered BOOLEAN DEFAULT 0 NOT NULL",
        "UPDATE media SET remembered = 1 WHERE kind = 'video'",
        "CREATE INDEX ix_media_place ON media (place)",
    ):
        connection.execute(text(statement))


def _remember_looks(connection: Connection) -> None:
    for statement in (
        "ALTER TABLE things DROP COLUMN note",
        "ALTER TABLE things DROP COLUMN value",
        "DROP INDEX ix_media_place",
        "ALTER TABLE media DROP COLUMN place",
        "ALTER TABLE detections ADD COLUMN look BLOB",
    ):
        connection.execute(text(statement))


# Entry N upgrades a database from version N+1 to N+2. A new database is created
# from the models at the latest version and skips them. Append, never edit.
MIGRATIONS: list[Callable[[Connection], None]] = [_add_items, _add_things, _remember_looks]
SCHEMA_VERSION = len(MIGRATIONS) + 1


class Database:
    """Owns the SQLite engine.

    SQLite allows one writer at a time. Every write happens in this process, so
    writers queue on a lock and open with BEGIN IMMEDIATE rather than discovering
    contention halfway through a transaction. WAL keeps readers unblocked.
    """

    def __init__(self, path: Path) -> None:
        self._engine = create_engine(
            f"sqlite:///{path}", connect_args={"check_same_thread": False, "timeout": 15}
        )
        event.listen(self._engine, "connect", _configure_connection)
        event.listen(self._engine, "begin", _begin)
        self._write_engine: Engine = self._engine.execution_options(vme_immediate=True)
        self._write_lock = threading.Lock()

    def initialize(self) -> None:
        with self._write_lock, self._write_engine.begin() as connection:
            version = connection.execute(text("PRAGMA user_version")).scalar_one()
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Library was created by a newer version (schema {version}, "
                    f"this build supports {SCHEMA_VERSION})"
                )
            if version == 0:
                Base.metadata.create_all(connection)
            else:
                for migrate in MIGRATIONS[version - 1 :]:
                    migrate(connection)
            connection.execute(text(f"PRAGMA user_version = {SCHEMA_VERSION}"))

    @contextmanager
    def read(self) -> Iterator[Session]:
        with Session(self._engine, expire_on_commit=False) as session:
            yield session

    @contextmanager
    def write(self) -> Iterator[Session]:
        with (
            self._write_lock,
            Session(self._write_engine, expire_on_commit=False) as session,
            session.begin(),
        ):
            yield session

    def dispose(self) -> None:
        self._engine.dispose()


def _configure_connection(connection: Any, _record: Any) -> None:
    # Hand transaction control to SQLAlchemy; sqlite3's implicit BEGIN would bypass _begin.
    connection.isolation_level = None
    cursor = connection.cursor()
    cursor.execute("PRAGMA journal_mode = WAL")
    cursor.execute("PRAGMA synchronous = NORMAL")
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.execute("PRAGMA cache_size = -65536")
    cursor.close()


def _begin(connection: Connection) -> None:
    immediate = connection.get_execution_options().get("vme_immediate", False)
    connection.exec_driver_sql("BEGIN IMMEDIATE" if immediate else "BEGIN")
