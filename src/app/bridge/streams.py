"""Durable Redis Streams fanout replacing lossy PostgreSQL LISTEN/NOTIFY."""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import redis
import redis.asyncio as aioredis
from redis.exceptions import ResponseError

logger = logging.getLogger(__name__)

DEFAULT_MAXLEN = 10_000
BLOCK_MS = 1_000
BATCH_COUNT = 50


def publish(
    client: redis.Redis,
    channel: str,
    event: dict[str, Any],
    *,
    maxlen: int = DEFAULT_MAXLEN,
) -> str:
    """Append one JSON event to a Redis Stream with approximate bounded retention."""
    entry_id = client.xadd(
        channel,
        {"payload": json.dumps(event, separators=(",", ":"), default=str)},
        maxlen=maxlen,
        approximate=True,
    )
    return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)


class RedisStreamFanout:
    """Consume events durably from a Redis Stream consumer group (implements `Fanout`)."""

    def __init__(
        self,
        url: str,
        channel: str,
        *,
        group: str = "algotr-api",
        consumer: str = "api-1",
        block_ms: int = BLOCK_MS,
        client: aioredis.Redis | None = None,
    ) -> None:
        self.url = url
        self.channel = channel
        self.group = group
        self.consumer = consumer
        self.block_ms = block_ms
        self._client = client

    async def _ensure_group(self, client: aioredis.Redis) -> None:
        try:
            await client.xgroup_create(self.channel, self.group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def listen(self) -> AsyncIterator[dict[str, Any]]:
        owned = self._client is None
        client = self._client or aioredis.from_url(self.url)
        try:
            await self._ensure_group(client)
            while True:
                response: Any = await client.xreadgroup(
                    self.group,
                    self.consumer,
                    {self.channel: ">"},
                    count=BATCH_COUNT,
                    block=self.block_ms,
                )
                if not response:
                    continue
                for _stream, messages in response:
                    for message_id, fields in messages:
                        raw = fields.get(b"payload") or fields.get("payload")
                        try:
                            text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                            yield json.loads(text)
                        except (ValueError, TypeError):
                            logger.warning("A stream event was not JSON: %s", message_id)
                        finally:
                            await client.xack(self.channel, self.group, message_id)
        finally:
            if owned:
                await client.aclose()
