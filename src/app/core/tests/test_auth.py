import pytest
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient

from app.core.auth import install_bearer_auth


def app_with(token: str | None) -> FastAPI:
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

    install_bearer_auth(app, lambda: token)
    return app


def test_requests_pass_through_when_no_token_is_configured() -> None:
    client = TestClient(app_with(None))
    assert client.get("/account").status_code == 200


def test_configured_token_protects_api_routes_while_leaving_probes_open() -> None:
    client = TestClient(app_with("top-secret-token"))
    assert client.get("/health").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.options("/account").status_code != 401

    missing = client.get("/account")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"

    wrong = client.get("/account", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401

    allowed = client.get("/account", headers={"Authorization": "Bearer top-secret-token"})
    assert allowed.status_code == 200


def test_configured_token_protects_websocket_stream() -> None:
    client = TestClient(app_with("ws-secret"))
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/stream"):
        pass

    with client.websocket_connect("/stream", headers={"Authorization": "Bearer ws-secret"}) as ws:
        assert ws.receive_text() == "ok"

    with client.websocket_connect("/stream?token=ws-secret") as ws:
        assert ws.receive_text() == "ok"
