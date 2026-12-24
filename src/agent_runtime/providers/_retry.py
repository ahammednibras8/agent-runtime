import httpx


def is_retryable(error: httpx.HTTPError) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 503

    return isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))


def validate_max_retries(max_retries: int) -> int:
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    return max_retries
