import httpx
import pytest

from agent_runtime.providers._retry import is_retryable


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (503, True),
        (401, False),
        (429, False),
        (500, False),
        (502, False),
        (504, False),
    ],
)
def test_retryable_http_status(status_code: int, expected: bool) -> None:
    request = httpx.Request("POST", "https://model.test/")
    response = httpx.Response(status_code, request=request)

    with pytest.raises(httpx.HTTPStatusError) as raised:
        response.raise_for_status()

    assert is_retryable(raised.value) is expected


@pytest.mark.parametrize(
    ("error_type", "expected"),
    [
        (httpx.ConnectError, True),
        (httpx.ConnectTimeout, True),
        (httpx.ReadTimeout, False),
        (httpx.WriteTimeout, False),
        (httpx.PoolTimeout, False),
        (httpx.ReadError, False),
    ],
)
def test_retryable_transport_error(
    error_type: type[httpx.TransportError], expected: bool
) -> None:
    error = error_type("Simulated transport failure")

    assert is_retryable(error) is expected
