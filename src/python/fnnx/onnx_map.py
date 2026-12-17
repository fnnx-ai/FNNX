"""Embedded extension types for scalar-valued ONNX maps."""

from __future__ import annotations

from typing import Any

_PREFIX = "NDContainer[ext::onnx_map_"
_KEYS = {"string", "int64"}
_VALUES = {"float32", "float64", "int64", "string"}


def parse_map_dtype(dtype: str) -> tuple[str, str] | None:
    if not dtype.startswith(_PREFIX) or not dtype.endswith("]"):
        return None
    key, _, value = dtype[len(_PREFIX) : -1].partition("_")
    return (key, value) if key in _KEYS and value in _VALUES else None


def map_dtype(key: str, value: str) -> str | None:
    if key not in _KEYS or value not in _VALUES:
        return None
    return f"{_PREFIX}{key}_{value}]"


def _scalar_schema(dtype: str) -> dict[str, Any]:
    if dtype == "string":
        return {"type": "string"}
    if dtype == "int64":
        return {"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1}
    limit = float.fromhex(
        "0x1.fffffep127" if dtype == "float32" else "0x1.fffffffffffffp1023"
    )
    return {"type": "number", "minimum": -limit, "maximum": limit}


def map_schema(key: str, value: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "keys": {
                "type": "array",
                "items": _scalar_schema(key),
                "uniqueItems": True,
            },
            "values": {"type": "array", "items": _scalar_schema(value)},
        },
        "required": ["keys", "values"],
        "additionalProperties": False,
    }
