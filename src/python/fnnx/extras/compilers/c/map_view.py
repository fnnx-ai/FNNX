"""FFI descriptors for maps borrowed by the generated C entrypoint."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from typing import Any

import numpy as np

from fnnx.extras.compilers.c.errors import HarnessError
from fnnx.extras.compilers.c.string_view import pack_strings


class MapView(ctypes.Structure):
    _fields_ = [
        ("keys", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("count", ctypes.c_size_t),
    ]


def _column(items: list[Any], dtype: np.dtype[Any], owners: list[Any]) -> np.ndarray:
    if dtype == np.dtype(object):
        if not all(isinstance(item, (str, bytes)) for item in items):
            raise HarnessError("Map strings must be str or UTF-8 bytes.")
        return pack_strings(np.asarray(items, dtype=object), owners)

    floating = dtype in (np.dtype(np.float32), np.dtype(np.float64))
    if not floating and dtype != np.dtype(np.int64):
        raise HarnessError(f"Unsupported map dtype {dtype}.")
    for item in items:
        if floating and isinstance(item, (float, np.floating)):
            continue
        if isinstance(item, (bool, np.timedelta64)) or not isinstance(
            item, (int, np.integer)
        ):
            raise HarnessError(f"Expected a scalar {dtype} in the map.")
        if not floating and not -(2**63) <= int(item) < 2**63:
            raise HarnessError("Map integer is outside the int64 range.")
    with np.errstate(over="raise", invalid="raise"):
        return np.asarray(items, dtype=dtype)


def pack_map(
    value: Any, key_dtype: np.dtype[Any], dtype: np.dtype[Any], owners: list[Any]
) -> np.ndarray:
    if not isinstance(value, Mapping):
        raise HarnessError("Expected a mapping for the map input.")
    if key_dtype not in (np.dtype(np.int64), np.dtype(object)):
        raise HarnessError(f"Unsupported map key dtype {key_dtype}.")
    keys: list[Any] = []
    values: list[Any] = []
    try:
        for key, item in value.items():
            keys.append(key)
            values.append(item)
        packed_keys = _column(keys, key_dtype, owners)
        # Python permits both "x" and b"x" as distinct keys; C sees the same bytes.
        encoded = {key.encode("utf-8") if isinstance(key, str) else key for key in keys}
        if len(encoded) != len(keys):
            raise HarnessError("Duplicate encoded map keys.")
        packed_values = _column(values, dtype, owners)
    except (TypeError, ValueError, OverflowError, FloatingPointError, KeyError) as exc:
        raise HarnessError(f"Invalid map input: {exc}") from exc
    owners.extend((packed_keys, packed_values))
    return np.array(
        (packed_keys.ctypes.data, packed_values.ctypes.data, len(keys)), dtype=MapView
    )
