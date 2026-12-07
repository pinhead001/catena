"""Batch processing: many independent requests at half price, answered within 24 hours."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")

BATCH_DISCOUNT = 0.5  # Anthropic and OpenAI both bill batch requests at half price


class BatchItemError(Exception):
    """One request in a batch that got no answer, in that request's place in the results.

    `kind` is "errored" (the request failed), "canceled" or "expired" (the
    batch ended before it ran). `retryable` is False for a request the API
    rejected as invalid, True otherwise.
    """

    def __init__(self, index: int, kind: str, message: str, retryable: bool = True) -> None:
        super().__init__(f"Request {index} {kind}: {message}")
        self.index = index
        self.kind = kind
        self.retryable = retryable


class BatchNotFinishedError(Exception):
    """Raised when `complete_batch()` stops waiting before the batch finished.

    The batch keeps running on the provider's side; collect its results later
    with `await provider.batch_results(error.batch_id)`.
    """

    def __init__(self, batch_id: str, waited_s: float) -> None:
        super().__init__(
            f"Batch {batch_id} had not finished after {waited_s:.0f}s; "
            f"collect it later with provider.batch_results({batch_id!r})"
        )
        self.batch_id = batch_id


def custom_id(index: int) -> str:
    """The id that ties a request in a batch to its result."""
    return f"req-{index}"


def index_of(custom_id: str) -> int:
    return int(custom_id.removeprefix("req-"))


async def wait_until(
    finished: Callable[[], Awaitable[bool]],
    batch_id: str,
    poll_interval: float,
    timeout: float | None,
) -> None:
    """Poll `finished()` every `poll_interval` seconds until it is true or `timeout` passes."""
    started = time.monotonic()
    while not await finished():
        waited = time.monotonic() - started
        if timeout is not None and waited + poll_interval > timeout:
            raise BatchNotFinishedError(batch_id, waited)
        await asyncio.sleep(poll_interval)


def in_order(found: dict[int, T], total: int) -> list[T | BatchItemError]:
    """Results by request index; a request with no result becomes an error."""
    size = max(total, max(found) + 1 if found else 0)
    return [
        found[index] if index in found else BatchItemError(index, "errored", "no result returned")
        for index in range(size)
    ]
