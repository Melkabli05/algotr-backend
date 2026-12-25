"""Pure multi-standard Shariah equity screening and holding-status state machine.

Implements the published quantitative thresholds of AAOIFI Shariah Standard No. 21, Dow Jones
Islamic Market (DJIM), S&P Shariah, and MSCI Islamic methodologies. Final religious rulings
(including crypto permissibility, grace-window duration, and purification jurisprudence) must be
confirmed by a qualified Shariah Supervisory Board (SSB).
"""

from collections.abc import Collection
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

StandardName = Literal["AAOIFI_21", "DJIM", "SP_SHARIAH", "MSCI_ISLAMIC"]
DenominatorType = Literal["market_cap", "market_cap_24m", "market_cap_36m", "total_assets"]
ComplianceStatus = Literal[
    "compliant",
    "watch",
    "breached_freeze_buys",
    "liquidation_window",
    "exited",
]

PROHIBITED_ACTIVITIES = frozenset(
    {
        "alcohol",
        "tobacco",
        "pork",
        "gambling",
        "conventional_finance",
        "conventional_insurance",
        "adult_entertainment",
        "weapons",
    }
)


class StandardRulebook(BaseModel, frozen=True):
    """Published screening thresholds for a recognized Shariah index methodology."""

    name: StandardName
    denominator: DenominatorType
    max_debt_ratio: float
    max_cash_ratio: float
    max_receivables_ratio: float | None = None
    max_impure_income_ratio: float = 0.05
    watch_buffer_fraction: float = 0.15


RULEBOOKS: dict[StandardName, StandardRulebook] = {
    "AAOIFI_21": StandardRulebook(
        name="AAOIFI_21",
        denominator="market_cap",
        max_debt_ratio=0.30,
        max_cash_ratio=0.30,
        max_receivables_ratio=None,
        max_impure_income_ratio=0.05,
    ),
    "DJIM": StandardRulebook(
        name="DJIM",
        denominator="market_cap_24m",
        max_debt_ratio=0.33,
        max_cash_ratio=0.33,
        max_receivables_ratio=0.33,
        max_impure_income_ratio=0.05,
    ),
    "SP_SHARIAH": StandardRulebook(
        name="SP_SHARIAH",
        denominator="market_cap_36m",
        max_debt_ratio=0.33,
        max_cash_ratio=0.33,
        max_receivables_ratio=0.49,
        max_impure_income_ratio=0.05,
    ),
    "MSCI_ISLAMIC": StandardRulebook(
        name="MSCI_ISLAMIC",
        denominator="total_assets",
        max_debt_ratio=1.0 / 3.0,
        max_cash_ratio=1.0 / 3.0,
        max_receivables_ratio=1.0 / 3.0,
        max_impure_income_ratio=0.05,
    ),
}


class FundamentalsSnapshot(BaseModel, frozen=True):
    """Point-in-time issuer financial data used to evaluate Shariah ratios."""

    symbol: str
    as_of: date
    total_revenue: float = Field(ge=0.0)
    impure_income: float = Field(default=0.0, ge=0.0)
    interest_bearing_debt: float = Field(ge=0.0)
    cash_and_interest_securities: float = Field(ge=0.0)
    accounts_receivable: float = Field(default=0.0, ge=0.0)
    denominator_value: float = Field(gt=0.0)
    activities: frozenset[str] = Field(default_factory=frozenset)


class RatioCheck(BaseModel, frozen=True):
    name: str
    value: float
    limit: float
    passed: bool

    @property
    def headroom(self) -> float:
        """Distance below the maximum allowed threshold (negative when breached)."""
        return self.limit - self.value


class ShariahVerdict(BaseModel, frozen=True):
    """Reproducible, timestamped Shariah screening result under a specific rulebook."""

    symbol: str
    standard: StandardName
    as_of: date
    status: Literal["compliant", "watch", "breached_freeze_buys"]
    allowed: bool
    business_passed: bool
    ratios: list[RatioCheck]
    min_headroom: float | None
    reasons: list[str]


def _check_business(
    activities: Collection[str], prohibited: frozenset[str] = PROHIBITED_ACTIVITIES
) -> tuple[bool, list[str]]:
    flagged = sorted({a.strip().lower() for a in activities} & prohibited)
    if flagged:
        return False, [f"Prohibited business activity: {', '.join(flagged)}"]
    return True, []


def evaluate(
    snapshot: FundamentalsSnapshot,
    standard: StandardName = "AAOIFI_21",
    *,
    prohibited: frozenset[str] = PROHIBITED_ACTIVITIES,
) -> ShariahVerdict:
    """Evaluate an issuer snapshot against a recognized Shariah screening rulebook."""
    book = RULEBOOKS[standard]
    business_ok, reasons = _check_business(snapshot.activities, prohibited)

    checks: list[RatioCheck] = []
    denom = snapshot.denominator_value
    debt_ratio = snapshot.interest_bearing_debt / denom
    checks.append(
        RatioCheck(
            name="debt",
            value=debt_ratio,
            limit=book.max_debt_ratio,
            passed=debt_ratio < book.max_debt_ratio,
        )
    )
    cash_ratio = snapshot.cash_and_interest_securities / denom
    checks.append(
        RatioCheck(
            name="cash_and_interest",
            value=cash_ratio,
            limit=book.max_cash_ratio,
            passed=cash_ratio < book.max_cash_ratio,
        )
    )
    if book.max_receivables_ratio is not None:
        rec_ratio = snapshot.accounts_receivable / denom
        checks.append(
            RatioCheck(
                name="receivables",
                value=rec_ratio,
                limit=book.max_receivables_ratio,
                passed=rec_ratio < book.max_receivables_ratio,
            )
        )
    if snapshot.total_revenue > 0:
        impure_ratio = snapshot.impure_income / snapshot.total_revenue
    else:
        impure_ratio = 0.0 if snapshot.impure_income == 0.0 else 1.0
    checks.append(
        RatioCheck(
            name="impure_income",
            value=impure_ratio,
            limit=book.max_impure_income_ratio,
            passed=impure_ratio < book.max_impure_income_ratio,
        )
    )

    for check in checks:
        if not check.passed:
            reasons.append(f"{check.name} ratio {check.value:.2%} >= {check.limit:.2%}")

    min_headroom = min(check.headroom for check in checks)
    all_passed = business_ok and all(check.passed for check in checks)
    near_limit = any(
        check.passed and check.headroom <= book.watch_buffer_fraction * check.limit
        for check in checks
    )
    if not all_passed:
        status: Literal["compliant", "watch", "breached_freeze_buys"] = "breached_freeze_buys"
    elif near_limit:
        status = "watch"
        reasons.append(f"Ratio within {book.watch_buffer_fraction:.0%} warning margin of threshold")
    else:
        status = "compliant"

    return ShariahVerdict(
        symbol=snapshot.symbol.upper(),
        standard=standard,
        as_of=snapshot.as_of,
        status=status,
        allowed=all_passed,
        business_passed=business_ok,
        ratios=checks,
        min_headroom=min_headroom,
        reasons=reasons,
    )


def next_holding_status(
    current: ComplianceStatus,
    verdict: ShariahVerdict,
    *,
    has_position: bool,
    grace_expired: bool = False,
) -> ComplianceStatus:
    """Transition a held security through the compliance lifecycle state machine."""
    if not has_position:
        return "exited" if current in ("breached_freeze_buys", "liquidation_window") else "exited"
    if verdict.status == "compliant":
        return "compliant"
    if verdict.status == "watch":
        return "watch"
    if grace_expired:
        return "liquidation_window"
    return "breached_freeze_buys"


def per_share_purification(
    shares_held: Decimal,
    impure_income_per_share: Decimal,
) -> Decimal:
    """AAOIFI Standard No. 21 pro-rata purification owed for a period (independent of dividends)."""
    if shares_held <= 0 or impure_income_per_share <= 0:
        return Decimal(0)
    return shares_held * impure_income_per_share


class MethodologyComparison(BaseModel, frozen=True):
    """Side-by-side comparison across all four recognized Shariah screening standards."""

    symbol: str
    as_of: date
    verdicts: dict[StandardName, ShariahVerdict]
    unanimous_allowed: bool
    disagreements: list[str]


def compare_standards(snapshot: FundamentalsSnapshot) -> MethodologyComparison:
    """Evaluate `snapshot` across AAOIFI 21, DJIM, S&P Shariah, and MSCI Islamic rulebooks."""
    results: dict[StandardName, ShariahVerdict] = {
        std: evaluate(snapshot, std) for std in RULEBOOKS
    }
    allowed_set = {v.allowed for v in results.values()}
    unanimous_allowed = len(allowed_set) == 1 and next(iter(allowed_set))
    disagreements: list[str] = []
    if len(allowed_set) > 1:
        passed = sorted(std for std, v in results.items() if v.allowed)
        failed = sorted(std for std, v in results.items() if not v.allowed)
        disagreements.append(
            f"Standards disagree: passed={', '.join(passed)}; failed={', '.join(failed)}"
        )
    return MethodologyComparison(
        symbol=snapshot.symbol.upper(),
        as_of=snapshot.as_of,
        verdicts=results,
        unanimous_allowed=unanimous_allowed,
        disagreements=disagreements,
    )
