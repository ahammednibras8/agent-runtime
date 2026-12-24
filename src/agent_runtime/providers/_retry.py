import httpx


def is_retryable(error: httpx.HTTPError) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 503

    return isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout))
