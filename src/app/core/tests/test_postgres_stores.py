import sqlalchemy as sa

from app.core.audit import PostgresAuditLog
from app.core.limits import PostgresLimitStore, defaults
from app.core.settings import Settings
from app.core.tables import audit_events


def test_postgres_audit_log_chains_and_detects_tampering(database: sa.engine.Engine) -> None:
    log = PostgresAuditLog(database)
    assert log.entries() == []
    assert log.verify().valid is True

    first = log.record("order", {"symbol": "SPUS", "qty": 10})
    second = log.record("compliance", {"symbol": "AAPL", "allowed": True})
    assert first.seq == 1
    assert second.seq == 2
    assert second.previous == first.hash
    assert [entry.seq for entry in log.entries(1)] == [2]
    assert [entry.seq for entry in log.entries()] == [1, 2]
    assert log.verify().valid is True

    with database.begin() as connection:
        connection.execute(
            sa.update(audit_events)
            .where(audit_events.c.seq == 1)
            .values(payload={"symbol": "TAMPERED", "qty": 10})
        )
    check = log.verify()
    assert check.valid is False
    assert check.broken_at == 1


def test_postgres_limit_store_persists_and_resets(database: sa.engine.Engine) -> None:
    settings = Settings(alpaca_api_key="PK123", alpaca_api_secret="secret")
    store = PostgresLimitStore(settings, database)
    base = defaults(settings)
    assert store.get() == base

    updated = base.model_copy(update={"daily_loss": 0.02})
    store.set(updated)
    fresh_store = PostgresLimitStore(settings, database)
    assert fresh_store.get().daily_loss == 0.02

    reset_limits = fresh_store.reset()
    assert reset_limits == base


def test_audit_log_factory_selects_backend(database: sa.engine.Engine) -> None:
    from app.core.audit import AuditLog, AuditStore, audit_log

    local = audit_log("local", database)
    assert isinstance(local, AuditLog)

    pg = audit_log("postgres", database)
    assert isinstance(pg, PostgresAuditLog)
    store: AuditStore = pg
    assert store.verify().valid is True
