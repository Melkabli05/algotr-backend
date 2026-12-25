from datetime import date
from decimal import Decimal

from app.features.compliance.standards import (
    FundamentalsSnapshot,
    evaluate,
    next_holding_status,
    per_share_purification,
)


def _snapshot(**overrides: object) -> FundamentalsSnapshot:
    base: dict[str, object] = {
        "symbol": "AAPL",
        "as_of": date(2026, 6, 30),
        "total_revenue": 1000.0,
        "impure_income": 10.0,
        "interest_bearing_debt": 100.0,
        "cash_and_interest_securities": 100.0,
        "accounts_receivable": 50.0,
        "denominator_value": 1000.0,
        "activities": frozenset(),
    }
    base.update(overrides)
    return FundamentalsSnapshot(**base)


def test_compliant_issuer_passes_aaoifi_21() -> None:
    verdict = evaluate(_snapshot(), "AAOIFI_21")
    assert verdict.allowed is True
    assert verdict.status == "compliant"
    assert verdict.business_passed is True
    assert verdict.reasons == []
    assert [r.name for r in verdict.ratios] == ["debt", "cash_and_interest", "impure_income"]


def test_watch_status_triggers_within_buffer() -> None:
    # 27% debt is below 30% AAOIFI limit but within the 5% watch buffer.
    verdict = evaluate(_snapshot(interest_bearing_debt=270.0), "AAOIFI_21")
    assert verdict.allowed is True
    assert verdict.status == "watch"
    assert verdict.min_headroom is not None and abs(verdict.min_headroom - 0.03) < 1e-9


def test_debt_and_impure_income_breaches_fail_closed() -> None:
    verdict = evaluate(
        _snapshot(interest_bearing_debt=310.0, impure_income=60.0),
        "AAOIFI_21",
    )
    assert verdict.allowed is False
    assert verdict.status == "breached_freeze_buys"
    assert any("debt ratio" in r for r in verdict.reasons)
    assert any("impure_income ratio" in r for r in verdict.reasons)


def test_prohibited_business_activity_fails_even_with_clean_ratios() -> None:
    verdict = evaluate(_snapshot(activities=frozenset({"Alcohol"})), "AAOIFI_21")
    assert verdict.allowed is False
    assert verdict.business_passed is False
    assert verdict.status == "breached_freeze_buys"


def test_djim_and_sp_include_receivables_ratio() -> None:
    snap = _snapshot(accounts_receivable=400.0)
    assert evaluate(snap, "DJIM").allowed is False
    assert evaluate(snap, "SP_SHARIAH").allowed is True


def test_zero_revenue_with_impure_income_breaches() -> None:
    verdict = evaluate(_snapshot(total_revenue=0.0, impure_income=1.0), "AAOIFI_21")
    assert verdict.allowed is False
    assert verdict.status == "breached_freeze_buys"


def test_holding_state_machine_transitions() -> None:
    breached = evaluate(_snapshot(interest_bearing_debt=350.0), "AAOIFI_21")
    assert (
        next_holding_status("compliant", breached, has_position=True, grace_expired=False)
        == "breached_freeze_buys"
    )
    assert (
        next_holding_status("breached_freeze_buys", breached, has_position=True, grace_expired=True)
        == "liquidation_window"
    )
    assert next_holding_status("liquidation_window", breached, has_position=False) == "exited"


def test_per_share_purification_handles_zero_and_positive() -> None:
    assert per_share_purification(Decimal("100"), Decimal("0.125")) == Decimal("12.500")
    assert per_share_purification(Decimal("0"), Decimal("0.125")) == Decimal("0")
    assert per_share_purification(Decimal("100"), Decimal("0")) == Decimal("0")
