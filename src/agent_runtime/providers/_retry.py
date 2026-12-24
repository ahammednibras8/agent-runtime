import math
import re
from asyncio import sleep
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import uniform

import httpx

_INITIAL_BACKOFF_SECONDS = 0.5
_MAX_BACKOFF_DOUBLINGS = 4

_HTTP_DATE = re.compile(
    r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), \d{2} [A-Z][a-z]{2} \d{4} \d\d:\d\d:\d\d GMT"
    r"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    r"\d{2}-[A-Z][a-z]{2}-\d{2} \d\d:\d\d:\d\d GMT"
    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [A-Z][a-z]{2} [ \d]\d \d\d:\d\d:\d\d \d{4}"
)


def is_retryable(error: httpx.HTTPError) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 503

    return isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))


def validate_max_retries(max_retries: int) -> int:
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    return max_retries


def backoff_delay(retries_used: int) -> float:
    """Return a delay in seconds. Before the first retry, retries_used is zero."""
    doublings = min(retries_used, _MAX_BACKOFF_DOUBLINGS)
    upper_bound = _INITIAL_BACKOFF_SECONDS * 2**doublings
    return uniform(0.0, upper_bound)


def _resolve_rfc850_year(retry_at: datetime, now: datetime) -> datetime:
    """Use HTTP's rolling 50-year cutoff for a two-digit year."""
    now = now.astimezone(UTC)
    cutoff_year = now.year + 50
    century = (cutoff_year // 100) * 100
    year = century + retry_at.year % 100

    candidate = (year, retry_at.month, retry_at.day, retry_at.time())
    cutoff = (cutoff_year, now.month, now.day, now.time())
    if candidate > cutoff:
        year -= 100

    return retry_at.replace(year=year)


def retry_after_seconds(value: str | None, *, now: datetime) -> float | None:
    """Return the requested delay in seconds, or None for an unusable header."""
    if value is None or not value.isascii():
        return None

    value = value.strip(" \t")
    if value.isdecimal():
        seconds = float(value)
        return seconds if math.isfinite(seconds) else None

    if not _HTTP_DATE.fullmatch(value):
        return None

    try:
        retry_at = parsedate_to_datetime(value)
        if "-" in value:  # Only the RFC 850 format uses hyphens.
            retry_at = _resolve_rfc850_year(retry_at, now)
    except ValueError:
        return None

    if retry_at.tzinfo is None:
        # The legacy asctime format omits GMT but still means UTC.
        retry_at = retry_at.replace(tzinfo=UTC)

    return max(0.0, (retry_at - now).total_seconds())


def retry_delay(error: httpx.HTTPError, *, retries_used: int, now: datetime) -> float:
    """Choose the delay in seconds for an already approved retry."""
    if isinstance(error, httpx.HTTPStatusError):
        value = error.response.headers.get("Retry-After")
        delay = retry_after_seconds(value, now=now)
        if delay is not None:
            return delay

    return backoff_delay(retries_used)


async def retry_model_request[T](
    send_once: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
) -> T:
    """Retry one model request within the caller's existing deadline."""
    retries_used = 0

    while True:
        try:
            return await send_once()
        except httpx.HTTPError as error:
            if retries_used >= max_retries or not is_retryable(error):
                raise

            delay = retry_delay(error, retries_used=retries_used, now=datetime.now(UTC))

        await sleep(delay)
        retries_used += 1
