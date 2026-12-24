from random import uniform

import httpx

_INITIAL_BACKOFF_SECONDS = 0.5
_MAX_BACKOFF_DOUBLINGS = 4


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
