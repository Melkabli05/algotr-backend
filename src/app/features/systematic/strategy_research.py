"""Evidence-backed research hypotheses, separate from executable strategy definitions.

A catalogue entry is not an approval to trade. Data requirements are explicit so a missing
point-in-time dataset cannot silently become a price-only proxy.
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel

Status = Literal["shadow", "research_ready", "blocked_data", "deferred"]


class ResearchCandidate(BaseModel, frozen=True):
    id: str
    display_name: str
    family: str
    hypothesis: str
    method: str
    required_data: list[str]
    current_data_gaps: list[str]
    evidence: list[str]
    status: Status
    trading_eligible: bool = False
    notes: str


CANDIDATES = (
    ResearchCandidate(
        id="residual-momentum-12-1",
        display_name="US equities — market-adjusted residual momentum, 12–1 months",
        family="momentum",
        hypothesis="Stocks with persistent idiosyncratic momentum may outperform conventional momentum with lower factor concentration.",  # noqa: E501
        method="Rank 12–1 month residual return, excluding the most recent month; estimate beta using lagged observations. Current implementation removes market exposure only.",  # noqa: E501
        required_data=[
            "point-in-time eligible universe",
            "daily total returns",
            "point-in-time market, size and value factor returns",
            "delisting returns",
        ],
        current_data_gaps=[
            "size and value factor histories are not wired into the scanner",
            "historical Shariah membership and delisted names are unavailable",
        ],
        evidence=[
            "Blitz, Huij & Martens (2011), Residual Momentum: https://doi.org/10.1016/j.jempfin.2011.01.003"  # noqa: E501
        ],
        status="shadow",
        notes="Already exists as resmom_12_1. Do not duplicate it. Until factor data is added, label it market-adjusted residual momentum, not full multi-factor residual momentum.",  # noqa: E501
    ),
    ResearchCandidate(
        id="quality-profitability-long-only",
        display_name="US equities — quality and gross profitability",
        family="fundamental",
        hypothesis="More profitable firms with stronger balance sheets and conservative investment may have better long-horizon risk-adjusted outcomes.",  # noqa: E501
        method="Pre-register a composite of gross profits/assets, operating profitability or ROA, balance-sheet strength, earnings stability and conservative asset growth; rank only the eligible long-only universe.",  # noqa: E501
        required_data=[
            "point-in-time fundamentals",
            "filing publication timestamps",
            "restatement-aware financial history",
            "delisted securities",
            "historical Shariah-screen status",
        ],
        current_data_gaps=[
            "SEC CompanyFacts PIT extractor is now available, but still needs a persisted historical panel and production backfill",  # noqa: E501
            "historical Shariah eligibility and delisted-security coverage remain incomplete",
        ],
        evidence=[
            "Novy-Marx (2013), The Other Side of Value: https://doi.org/10.1016/j.jfineco.2013.01.003",  # noqa: E501
            "Fama & French (2015), A Five-Factor Asset Pricing Model: https://doi.org/10.1016/j.jfineco.2014.10.010",  # noqa: E501
        ],
        status="blocked_data",
        notes="SEC CompanyFacts point-in-time extraction and nightly backfill are implemented. The candidate remains blocked until persisted coverage reaches the minimum sample and historical Shariah eligibility/delisted securities can be joined; absent factors must stay missing, not zero.",  # noqa: E501
    ),
    ResearchCandidate(
        id="defensive-low-volatility-long-only",
        display_name="US equities — trend-filtered defensive low-volatility ranking",
        family="defensive",
        hypothesis="Lower-volatility stocks may provide a defensive long-only sleeve, but the constrained portfolio must demonstrate value beyond lower realised risk.",  # noqa: E501
        method="Within the scanner’s existing trend, liquidity and gap filters, rank stocks by trailing 60-session annualised volatility (lower first); retain inverse-volatility sizing, a 10% single-name cap, monthly ranking and weekly eligibility exits.",  # noqa: E501
        required_data=[
            "point-in-time eligible universe",
            "daily total returns",
            "historical liquidity",
            "delisting returns",
            "historical Shariah screen",
        ],
        current_data_gaps=[
            "historical universe and Shariah status are incomplete",
            "survivorship and delisting bias remain",
        ],
        evidence=[
            "Frazzini & Pedersen (2014), Betting Against Beta: https://doi.org/10.1016/j.jfineco.2013.10.005"  # noqa: E501
        ],
        status="research_ready",
        notes="The scanner now includes low_vol_60 as a separately counted research variant. It is trend-filtered by the existing scanner eligibility rules. This is a long-only adaptation, not the paper's leveraged long-short BAB portfolio; it remains shadow-only until it beats the same-universe benchmark after costs.",  # noqa: E501
    ),
    ResearchCandidate(
        id="post-earnings-announcement-drift",
        display_name="US equities — post-earnings announcement drift",
        family="event_driven",
        hypothesis="A positive earnings surprise may be followed by gradual price adjustment after the public announcement.",  # noqa: E501
        method="Enter only after the announcement timestamp; rank by standardised unexpected earnings and/or abnormal announcement return, then measure post-event drift with realistic next-session execution.",  # noqa: E501
        required_data=[
            "historical earnings and announcement timestamps",
            "point-in-time consensus estimates",
            "restatement-aware reported values",
            "corporate actions and delisting returns",
            "historical Shariah status",
        ],
        current_data_gaps=[
            "EODHD historical actual/estimate and report-date fields can seed the event panel, but production backfill is still required",  # noqa: E501
            "provider does not expose a guaranteed intraday consensus snapshot; unknown release sessions must be excluded",  # noqa: E501
        ],
        evidence=[
            "Bernard & Thomas (1989), Post-Earnings-Announcement Drift: https://doi.org/10.2307/2491062"  # noqa: E501
        ],
        status="blocked_data",
        notes="EODHD Earnings.History ingestion is implemented. The candidate remains blocked until sufficient historical event coverage is persisted. Exclude missing estimates and unknown release sessions; preserve provider provenance. This is a research proxy, not a fully timestamped consensus-vintage feed.",  # noqa: E501
    ),
    ResearchCandidate(
        id="multi-asset-time-series-momentum",
        display_name="Screened ETFs — multi-asset, multi-horizon time-series trend",
        family="trend",
        hypothesis="Diversified time-series trend signals may provide defensive convexity when trends diversify across asset classes.",  # noqa: E501
        method="Blend pre-registered 50/100/150/200/250-session trend forecasts; scale each asset by trailing realised volatility; cap exposure at 1x; apply partial adjustment and explicit transaction costs.",  # noqa: E501
        required_data=[
            "long and overlapping total-return histories",
            "point-in-time tradability and liquidity",
            "issuer Shariah methodology and purification",
            "realistic spread and fill data",
        ],
        current_data_gaps=[
            "UMMA, SPWO, SPRE and SPSK histories are short or regime-concentrated",
            "issuer screening/purification needs verification",
            "cross-asset diversification is not established by the current sample",
        ],
        evidence=[
            "Moskowitz, Ooi & Pedersen (2012), Time Series Momentum: https://doi.org/10.1016/j.jfineco.2011.11.003",  # noqa: E501
            "Hurst, Ooi & Pedersen (2017), A Century of Evidence on Trend-Following Investing: https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing",  # noqa: E501
        ],
        status="research_ready",
        notes="A template is registered for research only. Historical evidence from futures does not transfer automatically to this ETF universe; test versus positive-mean asset holding and equal-weight baselines.",  # noqa: E501
    ),
)


def catalogue(
    coverage: Mapping[str, tuple[int, int, int]] | None = None,
) -> list[ResearchCandidate]:
    """Return candidates with readiness derived from persisted, usable source coverage.

    Coverage tuples are (distinct symbols, rows, minimum rows per symbol). These thresholds
    permit research experiments only; they never confer trading eligibility.
    """
    found = {item.id: item for item in CANDIDATES}
    if coverage is not None:
        quality = coverage.get("quality_snapshot", (0, 0, 0))
        if quality[0] >= 100 and quality[2] >= 3:
            item = found["quality-profitability-long-only"]
            found[item.id] = item.model_copy(
                update={
                    "status": "research_ready",
                    "current_data_gaps": [
                        "historical Shariah eligibility and delisted-security coverage remain incomplete"  # noqa: E501
                    ],
                }
            )
        else:
            item = found["quality-profitability-long-only"]
            found[item.id] = item.model_copy(
                update={
                    "status": "blocked_data",
                    "current_data_gaps": [
                        f"SEC PIT panel coverage is {quality[0]} symbols / {quality[1]} filing snapshots; need at least 100 symbols and 3 snapshots per symbol",  # noqa: E501
                        "historical Shariah eligibility and delisted-security coverage remain incomplete",  # noqa: E501
                    ],
                }
            )
        earnings = coverage.get("earnings_surprise", (0, 0, 0))
        if earnings[0] >= 100 and earnings[2] >= 8:
            item = found["post-earnings-announcement-drift"]
            found[item.id] = item.model_copy(
                update={
                    "status": "research_ready",
                    "current_data_gaps": [
                        "provider does not expose a guaranteed intraday consensus-vintage snapshot; treat as a documented proxy",  # noqa: E501
                        "historical Shariah status and delisted-security coverage remain incomplete",  # noqa: E501
                    ],
                }
            )
        else:
            item = found["post-earnings-announcement-drift"]
            found[item.id] = item.model_copy(
                update={
                    "status": "blocked_data",
                    "current_data_gaps": [
                        f"EODHD event panel coverage is {earnings[0]} symbols / {earnings[1]} events; need at least 100 symbols and 8 events per symbol",  # noqa: E501
                        "provider does not expose a guaranteed intraday consensus-vintage snapshot",
                        "historical Shariah status and delisted-security coverage remain incomplete",  # noqa: E501
                    ],
                }
            )
    return [found[item.id] for item in CANDIDATES]
