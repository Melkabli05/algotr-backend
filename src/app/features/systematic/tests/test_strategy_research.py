import pytest

from app.features.systematic import earnings_data, fundamental_data, strategy_research
from app.features.systematic.catalog import TEMPLATES


def test_research_catalog_covers_all_approved_research_families() -> None:
    found = {item.id: item for item in strategy_research.catalogue()}
    assert set(found) == {
        "residual-momentum-12-1",
        "quality-profitability-long-only",
        "defensive-low-volatility-long-only",
        "post-earnings-announcement-drift",
        "multi-asset-time-series-momentum",
    }
    assert found["quality-profitability-long-only"].status == "blocked_data"
    assert found["post-earnings-announcement-drift"].status == "blocked_data"
    assert all(not item.trading_eligible for item in found.values())


def test_multi_asset_trend_is_registered_as_a_research_template() -> None:
    spec = TEMPLATES["multi-asset-etf-trend-research"]
    assert spec.signal == "multitrend"
    assert spec.target_vol == 0.12
    assert spec.trade_rate == 0.25
    assert spec.universe == ["SPUS", "HLAL", "UMMA", "SPWO", "SPSK"]


def test_existing_strategy_ids_are_preserved_while_display_titles_are_clarified() -> None:
    assert "halal-etf-trend" in TEMPLATES
    assert TEMPLATES["halal-etf-trend"].title.startswith("Shariah-screened US equity ETFs")
    assert "btc-trend-200" in TEMPLATES
    assert TEMPLATES["btc-trend-200"].title.startswith("Spot BTC")


def test_quality_features_only_use_sec_facts_filed_by_the_as_of_date() -> None:
    from datetime import date

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2023-12-31", "filed": "2024-02-01", "val": 800},
                            {"end": "2024-12-31", "filed": "2025-01-30", "val": 1000},
                            {"end": "2024-12-31", "filed": "2025-03-01", "val": 1500},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                                "val": 400,
                            }
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                                "val": 200,
                            }
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                                "val": 100,
                            }
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                                "val": 250,
                            }
                        ]
                    }
                },
            }
        }
    }
    snapshot = fundamental_data.build_quality_snapshot("ACME", companyfacts, as_of=date(2025, 2, 1))
    assert snapshot.gross_profit_to_assets == 0.4
    assert snapshot.operating_profitability == 0.2
    assert snapshot.return_on_assets == 0.1
    assert snapshot.asset_growth == 0.25
    assert snapshot.latest_filing_date == date(2025, 1, 30)


def test_quality_history_builds_snapshots_on_filing_dates_only() -> None:
    from datetime import date

    companyfacts = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {"end": "2023-12-31", "filed": "2024-02-01", "val": 800},
                            {"end": "2024-12-31", "filed": "2025-01-30", "val": 1000},
                        ]
                    }
                },
                "GrossProfit": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "filed": "2025-01-30",
                                "val": 400,
                            }
                        ]
                    }
                },
            }
        }
    }
    snapshots = fundamental_data.build_quality_history("ACME", companyfacts)
    assert [row.as_of for row in snapshots] == [date(2024, 2, 1), date(2025, 1, 30)]


def test_eodhd_pead_events_require_estimate_and_known_release_session() -> None:
    from datetime import UTC, date, datetime

    payload = {
        "Earnings": {
            "History": {
                "2026-09-30": {
                    "date": "2026-09-30",
                    "reportDate": "2026-10-28",
                    "epsActual": 1.2,
                    "epsEstimate": 1.0,
                    "beforeAfterMarket": "AfterMarket",
                },
                "2026-06-30": {
                    "date": "2026-06-30",
                    "reportDate": "2026-07-28",
                    "epsActual": 0.8,
                    "epsEstimate": None,
                    "beforeAfterMarket": "BeforeMarket",
                },
                "2026-03-31": {
                    "date": "2026-03-31",
                    "reportDate": "2026-04-28",
                    "epsActual": 0.7,
                    "epsEstimate": 0.6,
                    "beforeAfterMarket": None,
                },
            }
        }
    }
    events = earnings_data.parse_history("acme", payload)
    assert len(events) == 1
    assert events[0].symbol == "ACME"
    assert events[0].surprise == pytest.approx(0.2)
    assert events[0].available_at == datetime(2026, 10, 29, 3, 59, 59, tzinfo=UTC)
    assert events[0].report_date == date(2026, 10, 28)


def test_research_candidates_only_unlock_after_persisted_coverage_thresholds() -> None:
    empty = {"quality_snapshot": (0, 0, 0), "earnings_surprise": (0, 0, 0)}
    blocked = {item.id: item for item in strategy_research.catalogue(empty)}
    assert blocked["quality-profitability-long-only"].status == "blocked_data"
    assert blocked["post-earnings-announcement-drift"].status == "blocked_data"

    sufficient = {"quality_snapshot": (100, 300, 3), "earnings_surprise": (100, 800, 8)}
    ready = {item.id: item for item in strategy_research.catalogue(sufficient)}
    assert ready["quality-profitability-long-only"].status == "research_ready"
    assert ready["post-earnings-announcement-drift"].status == "research_ready"
    assert all(not item.trading_eligible for item in ready.values())
