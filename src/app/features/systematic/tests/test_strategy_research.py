from app.features.systematic import strategy_research
from app.features.systematic.catalog import TEMPLATES
from app.features.systematic.router import read_research_catalog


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


def test_research_catalog_is_exposed_by_the_systematic_api() -> None:
    response = read_research_catalog()
    assert len(response) == 5
    assert all(candidate.trading_eligible is False for candidate in response)


def test_existing_strategy_ids_are_preserved_while_display_titles_are_clarified() -> None:
    assert "halal-etf-trend" in TEMPLATES
    assert TEMPLATES["halal-etf-trend"].title.startswith("Shariah-screened US equity ETFs")
    assert "btc-trend-200" in TEMPLATES
    assert TEMPLATES["btc-trend-200"].title.startswith("Spot BTC")
