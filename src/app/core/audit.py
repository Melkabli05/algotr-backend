import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

import pandas as pd
import sqlalchemy as sa
from pydantic import BaseModel
from pydantic_core import to_jsonable_python
from sqlalchemy.engine import Engine

from app.core.tables import audit_events

AUDIT_LOCK_KEY = 4_102_026

AUDIT_PATH = Path("data/audit.jsonl")
GENESIS = "0" * 64
PACKAGES = (
    "pandas",
    "numpy",
    "scipy",
    "arch",
    "nautilus_trader",
    "empyrical-reloaded",
    "torch",
    "stable-baselines3",
    "gymnasium",
)


class Entry(BaseModel):
    seq: int
    time: str
    kind: str
    payload: dict[str, Any]
    previous: str
    hash: str


class Verification(BaseModel):
    valid: bool
    entries: int
    broken_at: int | None = None


def digest(value: Any) -> str:
    """SHA-256 of the value's canonical JSON, so equal content always gives an equal hash."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


def chain_hash(entry: dict[str, Any]) -> str:
    return digest({key: entry[key] for key in ("seq", "time", "kind", "payload", "previous")})


class AuditLog:
    """An append-only JSON-lines log in which every entry carries the hash of the one before.

    Verification catches an entry edited, removed or reordered anywhere but the end. It cannot
    see entries cut off the end or a file rewritten with every hash recomputed, and it does not
    show that what was recorded is true, so entries hold the inputs needed to re-run and compare.
    """

    def __init__(self, path: Path = AUDIT_PATH) -> None:
        self.path = path
        self.lock = RLock()

    def entries(self, limit: int | None = None) -> list[Entry]:
        if not self.path.exists():
            return []
        lines = [line for line in self.path.read_text().splitlines() if line.strip()]
        found = [Entry.model_validate_json(line) for line in lines]
        return found if limit is None else found[-limit:]

    def _last_entry(self) -> Entry | None:
        """Read only the last non-empty JSONL entry in O(1) I/O instead of parsing the file."""
        if not self.path.exists():
            return None
        with self.path.open("rb") as log:
            log.seek(0, 2)
            end = log.tell()
            if end == 0:
                return None
            chunk_size = 8192
            position = end
            buffer = b""
            while position > 0:
                read_len = min(chunk_size, position)
                position -= read_len
                log.seek(position)
                buffer = log.read(read_len) + buffer
                lines = [line for line in buffer.splitlines() if line.strip()]
                if len(lines) >= 2 or (position == 0 and lines):
                    return Entry.model_validate_json(lines[-1].decode("utf-8"))
        return None

    def record(self, kind: str, payload: dict[str, Any]) -> Entry:
        with self.lock:
            last = self._last_entry()
            body: dict[str, Any] = {
                "seq": last.seq + 1 if last else 1,
                "time": datetime.now(UTC).isoformat(),
                "kind": kind,
                "payload": to_jsonable_python(payload, inf_nan_mode="null", fallback=str),
                "previous": last.hash if last else GENESIS,
            }
            entry = Entry(**body, hash=chain_hash(body))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as log:
                log.write(entry.model_dump_json() + "\n")
            return entry

    def verify(self) -> Verification:
        previous = GENESIS
        found = self.entries()
        for position, entry in enumerate(found, start=1):
            body = entry.model_dump(mode="json")
            if (
                entry.seq != position
                or entry.previous != previous
                or entry.hash != chain_hash(body)
            ):
                return Verification(valid=False, entries=len(found), broken_at=position)
            previous = entry.hash
        return Verification(valid=True, entries=len(found))

    def count(self, kind: str) -> int:
        return sum(entry.kind == kind for entry in self.entries())


class PostgresAuditLog:
    """Append-only hash-chained audit log backed by `platform.audit_events`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def entries(self, limit: int | None = None) -> list[Entry]:
        with self.engine.connect() as connection:
            if limit is None:
                rows = connection.execute(
                    sa.select(audit_events).order_by(audit_events.c.seq.asc())
                ).mappings()
                return [Entry.model_validate(dict(row)) for row in rows]
            rows = connection.execute(
                sa.select(audit_events).order_by(audit_events.c.seq.desc()).limit(limit)
            ).mappings()
            return [Entry.model_validate(dict(row)) for row in reversed(list(rows))]

    def record(self, kind: str, payload: dict[str, Any]) -> Entry:
        with self.engine.begin() as connection:
            connection.execute(
                sa.text("SELECT pg_advisory_xact_lock(:key)"), {"key": AUDIT_LOCK_KEY}
            )
            last_row = (
                connection.execute(
                    sa.select(audit_events.c.seq, audit_events.c.hash)
                    .order_by(audit_events.c.seq.desc())
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            body: dict[str, Any] = {
                "seq": int(last_row["seq"]) + 1 if last_row is not None else 1,
                "time": datetime.now(UTC).isoformat(),
                "kind": kind,
                "payload": to_jsonable_python(payload, inf_nan_mode="null", fallback=str),
                "previous": str(last_row["hash"]) if last_row is not None else GENESIS,
            }
            entry = Entry(**body, hash=chain_hash(body))
            connection.execute(sa.insert(audit_events).values(**entry.model_dump()))
            return entry

    def verify(self) -> Verification:
        previous = GENESIS
        found = self.entries()
        for position, entry in enumerate(found, start=1):
            body = entry.model_dump(mode="json")
            if (
                entry.seq != position
                or entry.previous != previous
                or entry.hash != chain_hash(body)
            ):
                return Verification(valid=False, entries=len(found), broken_at=position)
            previous = entry.hash
        return Verification(valid=True, entries=len(found))

    def count(self, kind: str) -> int:
        with self.engine.connect() as connection:
            found = connection.execute(
                sa.select(sa.func.count())
                .select_from(audit_events)
                .where(audit_events.c.kind == kind)
            ).scalar_one()
        return int(found)


class AuditStore(Protocol):
    """Common interface satisfied by JSONL `AuditLog` and PostgreSQL `PostgresAuditLog`."""

    def entries(self, limit: int | None = None) -> list[Entry]: ...

    def record(self, kind: str, payload: dict[str, Any]) -> Entry: ...

    def verify(self) -> Verification: ...

    def count(self, kind: str) -> int: ...


def audit_log(
    state_backend: str,
    engine: Engine | None = None,
    *,
    path: Path | None = None,
) -> AuditStore:
    """Return `PostgresAuditLog` when `state_backend == 'postgres'`, else JSONL `AuditLog`."""
    if state_backend == "postgres" and engine is not None:
        return PostgresAuditLog(engine)
    return AuditLog(AUDIT_PATH if path is None else path)


def fingerprint(frame: pd.DataFrame) -> dict[str, Any]:
    """What data a run saw: its span and a hash of every value, so any changed cell shows.

    Works for a price table indexed by date and for the long layout (date, tic, ...) alike.
    """
    content = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    content.update(",".join(map(str, frame.columns)).encode())
    if isinstance(frame.index, pd.DatetimeIndex):
        first, last = frame.index[0].isoformat(), frame.index[-1].isoformat()
    else:
        first, last = str(frame["date"].min()), str(frame["date"].max())
    symbols = sorted(frame["tic"].unique()) if "tic" in frame else list(frame.columns)
    return {
        "symbols": [str(symbol) for symbol in symbols],
        "rows": len(frame),
        "first": first,
        "last": last,
        "sha256": content.hexdigest(),
    }


def git_state(root: Path | None = None) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            done = subprocess.run(  # noqa: S603
                ["git", *args],  # noqa: S607
                cwd=root,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip()

    commit, status = run("rev-parse", "HEAD"), run("status", "--porcelain")
    return {"commit": commit, "uncommitted_changes": None if status is None else bool(status)}


def environment() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "packages": versions}


def manifest(
    config: dict[str, Any], data: dict[str, pd.DataFrame], seed: int | None = None
) -> dict[str, Any]:
    """Everything needed to re-run and compare: config, data, code and environment."""
    return {
        "config": config,
        "config_hash": digest(config),
        "data": {name: fingerprint(frame) for name, frame in data.items()},
        "git": git_state(),
        "environment": environment(),
        "seed": seed,
    }
