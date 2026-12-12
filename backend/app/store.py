"""Durable module records; a write only touches the records it changes.

Storage layout
--------------
``records(module, id, body, version)`` is the source of truth: one SQLite row
per business record.  A machine confirmation and an irrigation confirmation
therefore touch different rows through different short write scopes instead of
sharing one module-wide JSON rewrite.  ``find`` reads a single row by primary
key, so confirming one entry no longer has to parse the whole module.

``modules`` is kept only as the format used by older database files.  It is
migrated once into ``records`` (guarded by ``meta.records_v1``) and never
written afterwards, so a stale module blob cannot resurrect old records.

The database runs in WAL mode: a list query that is still reading a batch does
not block another module's commit, and committed readers see a consistent
snapshot.  Each action re-reads one row, applies its transition in memory, and
writes it back with a version compare-and-set, so one record can never be
written back over another record's newer state.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
import copy
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

from app.seed import SEED_ROWS


def _encode(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False)


class _ModuleScope:
    """A legacy module-wide edit: one snapshot of every row in the module."""

    kind = "module"

    def __init__(self, store: "Store", db: sqlite3.Connection, module: str,
                 rows: list[dict[str, Any]]) -> None:
        self.store = store
        self.db = db
        self.module = module
        self.rows_cache = rows

    def rows(self, module: str) -> list[dict[str, Any]]:
        if module == self.module:
            return self.rows_cache
        return self.store.read(self.db, module)

    def find(self, module: str, entry_id: int) -> dict[str, Any] | None:
        if module == self.module:
            return next(
                (row for row in self.rows_cache if int(row.get("id", 0)) == entry_id),
                None,
            )
        return self.store.find_in(self.db, module, entry_id)


class _EntryScope:
    """A single-record write scope: reads may be large, but only one row moves."""

    kind = "entry"

    def __init__(self, store: "Store", module: str, entry_id: int,
                 entry: dict[str, Any] | None) -> None:
        self.store = store
        self.module = module
        self.entry_id = entry_id
        self.entry = entry

    def rows(self, module: str) -> list[dict[str, Any]]:
        rows = self.store.read_outside(module)
        if module == self.module and self.entry is not None:
            rows = [
                self.entry if int(row.get("id", 0)) == self.entry_id else row
                for row in rows
            ]
        return rows

    def find(self, module: str, entry_id: int) -> dict[str, Any] | None:
        if module == self.module and entry_id == self.entry_id:
            return self.entry
        return self.store.find_outside(module, entry_id)


class Store:
    def __init__(self):
        self.path = Path(os.environ.get("WORKBENCH_DB", "runtime/workbench.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.active: ContextVar[_ModuleScope | _EntryScope | None] = ContextVar(
            "workbench_transaction", default=None
        )
        self._entry_locks: dict[tuple[str, int], threading.Lock] = {}
        self._entry_locks_guard = threading.Lock()
        with closing(self.connect()) as db:
            # WAL lets a long batch read and another module's commit proceed
            # independently; the old rollback journal let a reader hold the
            # shared lock a writer needed at commit time.
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS modules (name TEXT PRIMARY KEY, records TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS records ("
                "module TEXT NOT NULL, id INTEGER NOT NULL, body TEXT NOT NULL, "
                "version INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (module, id))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self._ensure_version_column(db)
            db.executemany(
                "INSERT OR IGNORE INTO modules VALUES (?,?)",
                [
                    (name, json.dumps(rows, ensure_ascii=False))
                    for name, rows in SEED_ROWS.items()
                ],
            )
            self._migrate(db)

    def connect(self) -> sqlite3.Connection:
        # Explicit transaction control keeps write scopes as short as the
        # actual UPDATE/INSERT; a busy timeout only matters for two writers.
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute("PRAGMA busy_timeout=30000")
        return db

    @staticmethod
    def _ensure_version_column(db: sqlite3.Connection) -> None:
        columns = {row[1] for row in db.execute("PRAGMA table_info(records)")}
        if "version" not in columns:
            try:
                db.execute(
                    "ALTER TABLE records ADD COLUMN version INTEGER NOT NULL DEFAULT 0"
                )
            except sqlite3.OperationalError:
                # Another process added it between our check and the alter.
                pass

    def _migrate(self, db: sqlite3.Connection) -> None:
        if db.execute("SELECT value FROM meta WHERE key='records_v1'").fetchone():
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            for name, encoded in db.execute("SELECT name, records FROM modules"):
                for row in json.loads(encoded):
                    db.execute(
                        "INSERT OR IGNORE INTO records(module, id, body, version) "
                        "VALUES (?,?,?,0)",
                        (name, int(row["id"]), _encode(row)),
                    )
            db.execute("INSERT OR REPLACE INTO meta VALUES ('records_v1','1')")
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise

    # ---- reads ---------------------------------------------------------

    @staticmethod
    def read(db: sqlite3.Connection, module: str) -> list[dict[str, Any]]:
        rows = db.execute(
            "SELECT body FROM records WHERE module=? ORDER BY id", (module,)
        ).fetchall()
        return [json.loads(body) for (body,) in rows]

    @staticmethod
    def find_in(db: sqlite3.Connection, module: str, entry_id: int) -> dict[str, Any] | None:
        row = db.execute(
            "SELECT body FROM records WHERE module=? AND id=?", (module, entry_id)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def read_outside(self, module: str) -> list[dict[str, Any]]:
        with closing(self.connect()) as db:
            return self.read(db, module)

    def find_outside(self, module: str, entry_id: int) -> dict[str, Any] | None:
        with closing(self.connect()) as db:
            return self.find_in(db, module, entry_id)

    def module_names(self) -> list[str]:
        return sorted(SEED_ROWS)

    def rows(self, module: str) -> list[dict[str, Any]]:
        scope = self.active.get()
        if scope is not None:
            return scope.rows(module)
        return self.read_outside(module)

    def find(self, module: str, entry_id: int) -> dict[str, Any] | None:
        scope = self.active.get()
        if scope is not None:
            return scope.find(module, entry_id)
        return self.find_outside(module, entry_id)

    def overview(self) -> dict[str, Any]:
        modules = []
        for key in self.module_names():
            rows = self.read_outside(key)
            modules.append(
                dict(
                    name=key,
                    created=len(rows),
                    pending=sum(bool(r.get("pending")) for r in rows),
                    abnormal=sum(bool(r.get("abnormal")) for r in rows),
                )
            )
        cards = [{"label": "业务模块", "value": len(modules)}]
        for field, label in [
            ("created", "记录总数"),
            ("pending", "待处理"),
            ("abnormal", "异常量"),
        ]:
            cards.append({"label": label, "value": sum(row[field] for row in modules)})
        return {"cards": cards, "modules": modules}

    # ---- writes --------------------------------------------------------

    @contextmanager
    def edit(self, module: str) -> Iterator[None]:
        """Legacy module-wide edit.

        Kept for compatibility with callers that need to mutate a whole
        snapshot.  Application actions use :meth:`run_entry` instead, which
        has a one-record write scope.
        """
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                rows = self.read(db, module)
                original = {int(row["id"]): _encode(row) for row in rows}
                token = self.active.set(_ModuleScope(self, db, module, rows))
                try:
                    yield
                    self._save_module(db, module, rows, original)
                finally:
                    self.active.reset(token)
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise

    @staticmethod
    def _save_module(db: sqlite3.Connection, module: str,
                     rows: list[dict[str, Any]],
                     original: dict[int, str]) -> None:
        current: set[int] = set()
        for row in rows:
            entry_id = int(row["id"])
            current.add(entry_id)
            body = _encode(row)
            if original.get(entry_id) == body:
                continue
            if entry_id in original:
                db.execute(
                    "UPDATE records SET body=?, version=version+1 "
                    "WHERE module=? AND id=?",
                    (body, module, entry_id),
                )
            else:
                db.execute(
                    "INSERT INTO records(module, id, body, version) VALUES (?,?,?,0)",
                    (module, entry_id, body),
                )
        for entry_id in set(original) - current:
            db.execute("DELETE FROM records WHERE module=? AND id=?", (module, entry_id))

    def insert_record(
        self,
        module: str,
        build: Callable[[int], dict[str, Any]],
    ) -> dict[str, Any]:
        """Allocate the next id and insert one record in a short write scope."""
        with closing(self.connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                next_id = db.execute(
                    "SELECT COALESCE(MAX(id),0)+1 FROM records WHERE module=?",
                    (module,),
                ).fetchone()[0]
                entry = build(int(next_id))
                db.execute(
                    "INSERT INTO records(module, id, body, version) VALUES (?,?,?,0)",
                    (module, int(entry["id"]), _encode(entry)),
                )
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
        return copy.deepcopy(entry)

    def _entry_lock(self, module: str, entry_id: int) -> threading.Lock:
        key = (module, entry_id)
        with self._entry_locks_guard:
            lock = self._entry_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._entry_locks[key] = lock
            return lock

    def run_entry(
        self,
        module: str,
        entry_id: int,
        callback: Callable[[], tuple[dict[str, Any] | None, str]],
    ) -> tuple[dict[str, Any] | None, str]:
        """Run one action against exactly one record.

        The read and the business transition happen before any SQLite write
        happens; the write itself is a single-row compare-and-set.  An
        in-process per-record lock serialises two submissions for the same
        record, while different records (and different modules) never wait for
        each other's snapshot load.
        """
        with self._entry_lock(module, entry_id):
            for _ in range(8):
                with closing(self.connect()) as db:
                    row = db.execute(
                        "SELECT body, version FROM records WHERE module=? AND id=?",
                        (module, entry_id),
                    ).fetchone()
                old_body = row[0] if row else None
                version = row[1] if row else None
                entry = json.loads(old_body) if old_body is not None else None

                scope = _EntryScope(self, module, entry_id, entry)
                token = self.active.set(scope)
                try:
                    result_entry, message = callback()
                finally:
                    self.active.reset(token)

                if entry is not None and result_entry is None:
                    # The action decided the record does not exist (or is not
                    # actionable); re-check under the write lock so a record
                    # created meanwhile cannot be skipped by a stale read.
                    with closing(self.connect()) as db:
                        db.execute("BEGIN IMMEDIATE")
                        try:
                            current = db.execute(
                                "SELECT 1 FROM records WHERE module=? AND id=?",
                                (module, entry_id),
                            ).fetchone()
                        finally:
                            db.execute("COMMIT")
                    if current:
                        continue
                    return None, message
                if result_entry is None:
                    return None, message
                new_body = _encode(entry)
                if new_body == old_body:
                    return copy.deepcopy(entry), message
                with closing(self.connect()) as db:
                    updated = db.execute(
                        "UPDATE records SET body=?, version=version+1 "
                        "WHERE module=? AND id=? AND version=?",
                        (new_body, module, entry_id, version),
                    ).rowcount
                if updated:
                    return copy.deepcopy(entry), message
                # Another process committed the same record in between;
                # re-read and apply this transaction's action on top of it.
            raise sqlite3.OperationalError(
                f"{module} {entry_id} 写入冲突，请重试"
            )


store = Store()
