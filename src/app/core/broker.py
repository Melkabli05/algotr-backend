from functools import lru_cache
from typing import Annotated

from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.historical.news import NewsClient
from alpaca.trading.client import TradingClient
from fastapi import Depends
from requests import PreparedRequest, Response
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from app.core.settings import Settings, get_settings

DATA_TIMEOUT = 60.0
TRADING_TIMEOUT: tuple[float, float] = (5.0, 20.0)
DATA_RETRIES = Retry(
    total=3,
    backoff_factor=1.0,
    status_forcelist=(429, 502, 503, 504),
    allowed_methods=("GET",),
    respect_retry_after_header=True,
    raise_on_status=False,
)


class TimeoutAdapter(HTTPAdapter):
    """Gives every request a timeout, which `requests` never does on its own."""

    def __init__(
        self,
        *args: object,
        timeout: float | tuple[float, float] = DATA_TIMEOUT,
        **kwargs: object,
    ) -> None:
        self.default_timeout = timeout
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    def send(
        self,
        request: PreparedRequest,
        stream: bool = False,
        timeout: float | tuple[float | None, float | None] | None = None,
        verify: bool | str = True,
        cert: str | tuple[str, str] | None = None,
        proxies: dict[str, str] | None = None,
    ) -> Response:
        return super().send(request, stream, timeout or self.default_timeout, verify, cert, proxies)


def hardened[C: StockHistoricalDataClient | CryptoHistoricalDataClient | NewsClient](
    client: C,
) -> C:
    """A market-data client that times out and retries dropped connections; its calls only read."""
    client._session.mount("https://", TimeoutAdapter(max_retries=DATA_RETRIES))
    return client


def check_static_mode(settings: Settings) -> None:
    """Fail fast if ALPACA_PAPER disagrees with ALPACA_TRADING_MODE or key prefix."""
    expected_paper = settings.alpaca_trading_mode == "paper"
    if settings.alpaca_paper != expected_paper:
        raise RuntimeError(
            f"Refusing to create trading client: ALPACA_PAPER={settings.alpaca_paper} "
            f"disagrees with ALPACA_TRADING_MODE={settings.alpaca_trading_mode}"
        )
    key = settings.alpaca_api_key.upper()
    if settings.alpaca_trading_mode == "paper" and key.startswith("AK"):
        raise RuntimeError(
            "Refusing to create trading client: live API key (AK*) configured in paper mode"
        )
    if settings.alpaca_trading_mode == "live" and key.startswith("PK"):
        raise RuntimeError(
            "Refusing to create trading client: paper API key (PK*) configured in live mode"
        )


def verify_trading_account(client: TradingClient, settings: Settings | None = None) -> None:
    """Verify the broker account itself matches the configured trading mode (PA* vs live)."""
    cfg = settings or get_settings()
    check_static_mode(cfg)
    account = client.get_account()
    number = str(
        account.get("account_number", "")
        if isinstance(account, dict)
        else getattr(account, "account_number", "") or ""
    )
    is_paper_account = number.upper().startswith("PA")
    if cfg.alpaca_trading_mode == "paper" and not is_paper_account:
        raise RuntimeError(
            f"Refusing to run in paper mode: account {number or '?'} is not a paper account (PA*)"
        )
    if cfg.alpaca_trading_mode == "live" and is_paper_account:
        raise RuntimeError(
            f"Refusing to run in live mode: account {number or '?'} is a paper account (PA*)"
        )


@lru_cache
def get_trading_client() -> TradingClient:
    """Trading client with static mode validation, strict timeouts, and zero automatic retries."""
    settings = get_settings()
    check_static_mode(settings)
    client = TradingClient(
        settings.alpaca_api_key,
        settings.alpaca_api_secret,
        paper=settings.alpaca_paper,
        raw_data=True,
    )
    client._session.mount("https://", TimeoutAdapter(timeout=TRADING_TIMEOUT, max_retries=0))
    return client


Trading = Annotated[TradingClient, Depends(get_trading_client)]


@lru_cache
def get_stock_data_client() -> StockHistoricalDataClient:
    settings = get_settings()
    return hardened(
        StockHistoricalDataClient(
            settings.alpaca_api_key, settings.alpaca_api_secret, raw_data=True
        )
    )


@lru_cache
def get_crypto_data_client() -> CryptoHistoricalDataClient:
    settings = get_settings()
    return hardened(
        CryptoHistoricalDataClient(
            settings.alpaca_api_key, settings.alpaca_api_secret, raw_data=True
        )
    )


@lru_cache
def get_news_client() -> NewsClient:
    settings = get_settings()
    return hardened(NewsClient(settings.alpaca_api_key, settings.alpaca_api_secret, raw_data=True))


def get_data_feed(settings: Annotated[Settings, Depends(get_settings)]) -> DataFeed:
    return settings.data_feed


StockData = Annotated[StockHistoricalDataClient, Depends(get_stock_data_client)]
CryptoData = Annotated[CryptoHistoricalDataClient, Depends(get_crypto_data_client)]
Feed = Annotated[DataFeed, Depends(get_data_feed)]
