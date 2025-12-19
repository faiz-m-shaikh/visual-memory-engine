"""Persistence for user-editable preferences."""

import threading

from vme.config import Preferences
from vme.db.models import PreferenceRow
from vme.db.session import Database


class PreferenceStore:
    def __init__(self, database: Database) -> None:
        self._database = database
        self._lock = threading.Lock()
        self._current: Preferences | None = None

    def get(self) -> Preferences:
        with self._lock:
            if self._current is None:
                with self._database.read() as session:
                    row = session.get(PreferenceRow, 1)
                self._current = Preferences.model_validate(row.value) if row else Preferences()
            return self._current.model_copy(deep=True)

    def save(self, preferences: Preferences) -> None:
        with self._lock:
            with self._database.write() as session:
                session.merge(PreferenceRow(id=1, value=preferences.model_dump(mode="json")))
            self._current = preferences.model_copy(deep=True)
