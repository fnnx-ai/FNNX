"""FFI representation of borrowed, length-delimited UTF-8 bytes."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from fnnx.extras.compilers.c.errors import HarnessError


class StringView(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("length", ctypes.c_size_t)]


class StringBuffer(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("capacity", ctypes.c_size_t),
        ("required", ctypes.c_size_t),
    ]


def pack_strings(array: np.ndarray, owners: list[Any]) -> np.ndarray:
    packed = np.zeros(array.shape, dtype=StringView)
    for index, value in enumerate(array.flat):
        try:
            if isinstance(value, str):
                payload = value.encode("utf-8")
            elif isinstance(value, bytes):
                value.decode("utf-8")
                payload = value
            else:
                raise HarnessError(
                    f"String element {index} must be str or UTF-8 bytes."
                )
        except UnicodeError as exc:
            raise HarnessError(f"Invalid UTF-8 at string element {index}.") from exc
        if payload:
            data = ctypes.create_string_buffer(payload)
            owners.append(data)
            packed.flat[index] = (ctypes.addressof(data), len(payload))
    return packed


def unpack_strings(packed: np.ndarray) -> np.ndarray:
    result = np.empty(packed.shape, dtype=object)
    for index, view in enumerate(packed.flat):
        size = int(view["length"])
        data = int(view["data"])
        if size and not data:
            raise HarnessError(f"Null data at nonempty string element {index}.")
        result.flat[index] = (
            ctypes.string_at(data, size).decode("utf-8") if size else ""
        )
    if packed.shape[-1] == 1:
        return result[..., 0]
    joined = np.empty(packed.shape[:-1], dtype=object)
    for index, row in enumerate(result.reshape(-1, packed.shape[-1])):
        joined.flat[index] = "".join(row)
    return joined
