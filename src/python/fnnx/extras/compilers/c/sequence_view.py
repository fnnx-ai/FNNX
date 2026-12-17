"""FFI descriptors for caller-owned tensor sequences and borrowed output spans."""

from __future__ import annotations

import ctypes
import math
from typing import Any

import numpy as np

from fnnx.extras.compilers.c.errors import HarnessError


class TensorView(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.c_void_p),
        ("rank", ctypes.c_size_t),
    ]


class SequenceView(ctypes.Structure):
    _fields_ = [("items", ctypes.c_void_p), ("count", ctypes.c_size_t)]


class SequencePart(ctypes.Structure):
    _fields_ = [
        ("items", ctypes.c_void_p),
        ("count", ctypes.c_size_t),
        ("repeat", TensorView),
        ("present", ctypes.c_int),
    ]


def aligned_input(array: np.ndarray) -> np.ndarray:
    # NumPy reports every empty view as aligned, even at an odd byte offset.
    if array.size and array.flags.c_contiguous and array.flags.aligned:
        return array
    return array.copy(order="C")


def pack_sequence(
    name: str, values: Any, dtype: np.dtype[Any], owners: list[Any]
) -> np.ndarray:
    if not isinstance(values, (list, tuple)):
        raise HarnessError(f"Input `{name}` requires a sequence of tensors.")
    items = (TensorView * len(values))()
    owners.append(items)
    for i, value in enumerate(values):
        array = np.asarray(value)
        if array.dtype != dtype:
            raise HarnessError(
                f"Input `{name}` item {i} has dtype {array.dtype}, expected {dtype}."
            )
        shape = (ctypes.c_int64 * array.ndim)(*array.shape)
        contiguous = aligned_input(array)
        owners.extend((shape, contiguous))
        items[i] = TensorView(
            contiguous.ctypes.data, ctypes.addressof(shape), array.ndim
        )
    return np.array((ctypes.addressof(items), len(items)), dtype=SequenceView)


def _read_item(item: TensorView, dtype: np.dtype[Any]) -> np.ndarray:
    shape = (
        tuple((ctypes.c_int64 * item.rank).from_address(item.shape))
        if item.rank
        else ()
    )
    size = math.prod(shape) * dtype.itemsize
    if not size:
        return np.empty(shape, dtype=dtype)
    if not item.data:
        raise HarnessError("Null data in a nonempty sequence item.")
    return (
        np.frombuffer(ctypes.string_at(item.data, size), dtype=dtype)
        .reshape(shape)
        .copy()
    )


def unpack_sequence(data: np.ndarray, dtype: np.dtype[Any]) -> list[np.ndarray] | None:
    parts = (SequencePart * len(data)).from_address(data.ctypes.data)
    if not parts[0].present:
        return None
    outputs: list[np.ndarray] = []
    for part in parts:
        if part.items:
            items = (TensorView * part.count).from_address(part.items)
            outputs.extend(_read_item(item, dtype) for item in items)
        else:
            outputs.extend(_read_item(part.repeat, dtype) for _ in range(part.count))
    return outputs


class SequenceBuffer(ctypes.Structure):
    _fields_ = [
        ("items", ctypes.c_void_p),
        ("shapes", ctypes.c_void_p),
        ("data", ctypes.c_void_p),
        ("item_capacity", ctypes.c_size_t),
        ("shape_capacity", ctypes.c_size_t),
        ("element_capacity", ctypes.c_size_t),
        ("count", ctypes.c_size_t),
        ("dims", ctypes.c_size_t),
        ("elements", ctypes.c_size_t),
    ]


def size_sequence(data: np.ndarray, dtype: np.dtype[Any], owners: list[Any]) -> None:
    buffer = SequenceBuffer.from_address(data.ctypes.data)
    items = (TensorView * max(1, buffer.count))()
    shapes = np.empty(buffer.dims, dtype=np.int64)
    values = np.empty(buffer.elements, dtype=dtype)
    owners.extend((items, shapes, values))
    buffer.items = ctypes.addressof(items)
    buffer.shapes = shapes.ctypes.data
    buffer.data = values.ctypes.data
    buffer.item_capacity = buffer.count
    buffer.shape_capacity = buffer.dims
    buffer.element_capacity = buffer.elements


def unpack_buffer(data: np.ndarray, dtype: np.dtype[Any]) -> list[np.ndarray]:
    buffer = SequenceBuffer.from_address(data.ctypes.data)
    if buffer.count > buffer.item_capacity:
        raise HarnessError("The returned tensor sequence exceeds its capacity.")
    items = (TensorView * buffer.count).from_address(buffer.items)
    return [_read_item(item, dtype) for item in items]
