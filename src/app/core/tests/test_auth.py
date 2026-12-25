import pytest
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient

from app.core.auth import install_bearer_auth


def app_with(
    token: str | None, *, fail_closed: bool = False, allow_query_token: bool = False
) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> dict[str, str]:
        return {"ok": "true"}

    @app.get("/account")
    def account() -> dict[str, str]:
        return {"cash": "1000"}

    @app.websocket("/stream")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("ok")
        await websocket.close()

    install_bearer_auth(
        app,
        lambda: token,
        fail_closed_provider=lambda: fail_closed,
        allow_query_token_provider=lambda: allow_query_token,
    )
    return app


def test_requests_pass_through_in_dev_when_no_token_is_configured() -> None:
    client = TestClient(app_with(None, fail_closed=False))
    assert client.get("/account").status_code == 200


def test_requests_fail_closed_when_required_and_token_missing() -> None:
    client = TestClient(app_with(None, fail_closed=True))
    assert client.get("/health").status_code == 200
    assert client.get("/account").status_code == 503
    assert client.get("/metrics").status_code == 503
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/stream"):
        pass


def test_configured_token_protects_api_and_metrics_while_leaving_health_open() -> None:
    client = TestClient(app_with("top-secret-token"))
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 401
    assert (
        client.get("/metrics", headers={"Authorization": "Bearer top-secret-token"}).status_code
        == 200
    )
    assert client.options("/account").status_code != 401

    missing = client.get("/account")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"

    wrong = client.get("/account", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401

    allowed = client.get("/account", headers={"Authorization": "Bearer top-secret-token"})
    assert allowed.status_code == 200


def test_configured_token_protects_websocket_stream_and_disables_query_token_by_default() -> None:
    client = TestClient(app_with("ws-secret"))
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/stream"):
        pass

    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/stream?token=ws-secret"):
        pass

    with client.websocket_connect("/stream", headers={"Authorization": "Bearer ws-secret"}) as ws:
        assert ws.receive_text() == "ok"

    opt_in = TestClient(app_with("ws-secret", allow_query_token=True))
    with opt_in.websocket_connect("/stream?token=ws-secret") as ws:
        assert ws.receive_text() == "ok"
