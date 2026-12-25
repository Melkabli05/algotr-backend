import asyncio

import fakeredis
import fakeredis.aioredis

from app.bridge import streams


def test_publish_and_consume_stream_event_durably() -> None:
    async def run() -> list[dict[str, object]]:
        server = fakeredis.FakeServer()
        sync_client = fakeredis.FakeRedis(server=server)
        async_client = fakeredis.aioredis.FakeRedis(server=server)
        streams.publish(sync_client, "node_events", {"kind": "fill", "symbol": "SPUS"})
        streams.publish(sync_client, "node_events", {"kind": "halt", "reason": "manual"})

        fanout = streams.RedisStreamFanout(
            "redis://fake",
            "node_events",
            block_ms=10,
            client=async_client,
        )
        received: list[dict[str, object]] = []
        async for event in fanout.listen():
            received.append(event)
            if len(received) == 2:
                break
        await async_client.aclose()
        return received

    events = asyncio.run(run())
    assert events == [
        {"kind": "fill", "symbol": "SPUS"},
        {"kind": "halt", "reason": "manual"},
    ]
