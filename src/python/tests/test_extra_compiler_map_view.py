from __future__ import annotations

import ctypes
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from fnnx.extras.compilers.c.errors import HarnessError
from fnnx.extras.compilers.c.map_view import MapView, pack_map
from fnnx.extras.compilers.c.string_view import StringView


def _strings(address: int, count: int) -> list[bytes]:
    views = (StringView * count).from_address(address)
    return [ctypes.string_at(s.data, s.length) if s.length else b"" for s in views]


def test_string_columns_are_borrowed_utf8_views() -> None:
    owners: list[Any] = []
    data = {"": b"zero", b"x\0": "π\0y", "x": ""}
    result = pack_map(
        MappingProxyType(data), np.dtype(object), np.dtype(object), owners
    )
    data.clear()
    assert result.shape == () and result.nbytes == ctypes.sizeof(MapView)
    view = MapView.from_address(result.ctypes.data)
    assert view.count == 3
    assert _strings(view.keys, view.count) == [b"", b"x\0", b"x"]
    assert _strings(view.values, view.count) == [b"zero", "π\0y".encode(), b""]


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_numeric_columns_keep_keys_paired(dtype: type[np.generic]) -> None:
    owners: list[Any] = []
    values = {np.uint64(8): 72, -(2**63): -3, 2**63 - 1: np.int32(2)}
    result = pack_map(values, np.dtype(np.int64), np.dtype(dtype), owners)
    view = MapView.from_address(result.ctypes.data)
    assert view.count == len(values)
    keys = (ctypes.c_int64 * view.count).from_address(view.keys)
    assert list(keys) == [8, -(2**63), 2**63 - 1]
    expected = np.array([72, -3, 2], dtype=dtype)
    assert ctypes.string_at(view.values, expected.nbytes) == expected.tobytes()


def test_empty_map_and_float_values() -> None:
    owners: list[Any] = []
    empty = pack_map({}, np.dtype(object), np.dtype(np.float32), owners)
    assert MapView.from_address(empty.ctypes.data).count == 0
    data = pack_map(
        {"a": 0.125, "b": np.float32(-0.75)},
        np.dtype(object),
        np.dtype(np.float32),
        owners,
    )
    view = MapView.from_address(data.ctypes.data)
    assert list((ctypes.c_float * view.count).from_address(view.values)) == [
        0.125,
        -0.75,
    ]


@pytest.mark.parametrize(
    ("data", "key", "value"),
    [
        ([], "i8", "f4"),
        ({True: 1}, "i8", "i8"),
        ({1: np.timedelta64(1, "ms")}, "i8", "i8"),
        ({2**63: 1}, "i8", "i8"),
        ({-(2**63) - 1: 1}, "i8", "i8"),
        ({np.uint64(2**64 - 1): 1}, "i8", "i8"),
        ({1.0: 1}, "i8", "i8"),
        ({1: 1.0}, "i8", "i8"),
        ({1: 2**63}, "i8", "i8"),
        ({1: 1e80}, "i8", "f4"),
        ({1: 2**1024}, "i8", "f8"),
        ({1: True}, "i8", "f4"),
        ({1: 1j}, "i8", "f4"),
        ({1: [1]}, "i8", "f4"),
        ({1: "1"}, "i8", "f4"),
        ({"x": 1, b"x": 2}, "O", "i8"),
        ({b"\xff": 1}, "O", "i8"),
        ({"a": "\ud800"}, "O", "O"),
        ({1: 1}, "O", "i8"),
        ({"x": 3}, "O", "O"),
        ({}, "i4", "i8"),
        ({}, "i8", "f2"),
    ],
)
def test_malformed_map_is_rejected(data: object, key: str, value: str) -> None:
    with pytest.raises(HarnessError):
        pack_map(data, np.dtype(key), np.dtype(value), [])
