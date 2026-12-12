"""Asynchronous request scheduling for local recurrent rollout workers."""

from __future__ import annotations

import asyncio
import heapq
from types import SimpleNamespace
from typing import Any, Coroutine, Optional
from urllib.parse import urlunsplit
from uuid import uuid4

import aiohttp
from cachetools import LRUCache
from omegaconf import DictConfig
from verl.workers.rollout.async_server import AsyncLLMServerManager, ChatCompletionScheduler


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


class ChatCompletionProxy(ChatCompletionScheduler):
    """Balance requests across inference workers supplied by the trainer."""

    def __init__(
        self,
        config: DictConfig,
        model_path: str,
        server_addresses: list[str],
        max_cache_size: int = 10000,
    ) -> None:
        self.config = config
        self.model_name = "/".join(model_path.split("/")[-2:])
        self.weighted_addresses = [[0, address] for address in server_addresses]
        heapq.heapify(self.weighted_addresses)
        self.request_id_to_address = LRUCache(maxsize=max_cache_size)
        self._num_addresses = len(server_addresses)
        self._session: aiohttp.ClientSession | None = None

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=self._num_addresses * 1024,
                limit_per_host=1024,
                keepalive_timeout=600,
            )
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=None, connect=30),
            )
        return self._session

    async def submit_chat_completions(self, callback, callback_additional_info, **request) -> None:
        del callback, callback_additional_info, request
        raise NotImplementedError("Callback submission is not used by recurrent rollouts.")

    async def _request(self, address: str, request: dict[str, Any]) -> Any:
        headers = request.pop("extra_headers", {})
        endpoint = urlunsplit(("http", address, "/v1/chat/completions", "", ""))
        async with self.session.post(endpoint, headers=headers, json=request) as response:
            response.raise_for_status()
            return _namespace(await response.json())

    async def get_chat_completions(
        self,
        model: Optional[str] = None,
        **request: Any,
    ) -> tuple[Optional[Any], Optional[Exception]]:
        model = model or self.model_name
        headers = request.setdefault("extra_headers", {})
        request_id = headers.get("x-request-id")
        if request_id and request_id.startswith("chatcmpl-"):
            request_id = request_id.removeprefix("chatcmpl-")
            headers["x-request-id"] = request_id

        if request_id and request_id in self.request_id_to_address:
            address = self.request_id_to_address[request_id]
        else:
            if not self.weighted_addresses:
                return None, RuntimeError("No inference worker is available.")
            weight, address = heapq.heappop(self.weighted_addresses)
            heapq.heappush(self.weighted_addresses, [weight + 1, address])
            request_id = uuid4().hex
            self.request_id_to_address[request_id] = address
            headers["x-request-id"] = request_id

        payload = {"model": model, **request}
        exception: Exception | None = None
        for attempt in range(6):
            try:
                return await self._request(address, dict(payload)), None
            except Exception as error:
                exception = error
                if attempt < 5:
                    await asyncio.sleep(min(2**attempt, 16))
        return None, exception


async def _identity(coroutine: Coroutine) -> Any:
    return await coroutine


def run_coroutine_in_chat_scheduler_loop(
    async_server: AsyncLLMServerManager,
    coroutine: Coroutine,
) -> Any:
    """Execute a rollout coroutine on the scheduler event loop."""
    if async_server.chat_scheduler is None:
        raise RuntimeError("The chat scheduler has not been initialized.")
    future = asyncio.run_coroutine_threadsafe(_identity(coroutine), async_server.chat_scheduler_loop)
    return future.result()
