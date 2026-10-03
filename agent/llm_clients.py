"""Own SDK connections for one server lifespan without sharing async clients across loops."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Dict, Optional, Tuple

from .async_utils import run_in_thread
from .observability import get_logger, log_event

logger = get_logger(__name__)
_Key = Tuple[str, str, float, int]


def _log_close_failure(exc: Exception) -> None:
    try:
        log_event(logger, logging.WARNING, "llm.client.close_failed", error_type=type(exc).__name__)
    except Exception:
        pass


class LLMClientPool:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._lock = threading.Lock()
        self._sync: Dict[_Key, Any] = {}
        self._async: Dict[_Key, Any] = {}
        self._key_locks: Dict[_Key, Any] = {}
        self._building: Dict[_Key, threading.Event] = {}
        self._closed = False
        self._close_lock = asyncio.Lock()

    def sync_client(self, *, api_key: str, base_url: Optional[str],
                    timeout: float, max_retries: int) -> Optional[Any]:
        key = (api_key, base_url or "", float(timeout), int(max_retries))
        with self._lock:
            if self._closed:
                return None
            if key not in self._sync:
                from openai import OpenAI

                self._sync[key] = OpenAI(
                    api_key=api_key, base_url=base_url or None,
                    timeout=key[2], max_retries=key[3],
                )
            return self._sync[key]

    async def async_client(self, *, api_key: str, base_url: Optional[str],
                           timeout: float, max_retries: int) -> Optional[Any]:
        if asyncio.get_running_loop() is not self._loop:
            return None
        key = (api_key, base_url or "", float(timeout), int(max_retries))
        with self._lock:
            if self._closed:
                return None
            if key in self._async:
                return self._async[key]
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        return await run_in_thread(self._create_async, key, key_lock)

    def _create_async(self, key: _Key, key_lock: Any) -> Optional[Any]:
        with key_lock:
            with self._lock:
                if self._closed:
                    return None
                if key in self._async:
                    return self._async[key]
                finished = threading.Event()
                self._building[key] = finished
            try:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(
                    api_key=key[0], base_url=key[1] or None,
                    timeout=key[2], max_retries=key[3],
                )
                # Cache inside the worker: a cancelled waiter cannot orphan it.
                with self._lock:
                    self._async[key] = client
                return client
            finally:
                with self._lock:
                    self._building.pop(key, None)
                    finished.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = list(self._sync.values())
            self._sync.clear()
        for client in clients:
            try:
                client.close()
            except Exception as exc:
                _log_close_failure(exc)

    async def aclose(self, *, close_sync: bool = True) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("Client pool must close on its owning event loop")
        async with self._close_lock:
            with self._lock:
                self._closed = True
                building = list(self._building.values())
            # Constructors already running still publish their clients before
            # signalling completion. Do not hold the cache lock while waiting.
            for finished in building:
                await run_in_thread(finished.wait)
            with self._lock:
                clients = list(self._async.values())
                self._async.clear()
            for client in clients:
                try:
                    await client.close()
                except Exception as exc:
                    _log_close_failure(exc)
            if close_sync:
                await asyncio.to_thread(self.close)


_default_pool: Optional[LLMClientPool] = None
_default_lock = threading.Lock()


def set_default_client_pool(pool: Optional[LLMClientPool]) -> None:
    global _default_pool
    with _default_lock:
        _default_pool = pool


def get_default_client_pool() -> Optional[LLMClientPool]:
    with _default_lock:
        return _default_pool
