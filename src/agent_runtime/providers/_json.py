import json
import math


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON must contain only finite numbers")
    return number


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key in JSON object")
    return obj


def decode_json(raw: str | bytes) -> object:
    return json.loads(
        raw,
        parse_float=_finite_float,
        parse_constant=_finite_float,
        object_pairs_hook=_unique_object,
    )
