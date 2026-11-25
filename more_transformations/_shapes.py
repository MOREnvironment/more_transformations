"""Shape checks of the public functions (private)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from collections.abc import Callable


def as_float(x: Any) -> NDArray[np.float64]:
    """``x`` as a float array. ``TypeError`` for a value that is not a real number or an array of real numbers
    (``None``, a string, a complex number, a symbolic or other object), ``ValueError`` for a ragged sequence."""
    a = np.asarray(x)
    kind = a.dtype.kind
    if kind == "O":
        if not all(isinstance(e, (int, float, np.integer, np.floating, np.bool_)) for e in a.flat):
            raise TypeError(f"expected real numbers, got {type(x).__name__}")
    elif kind not in "biuf":
        raise TypeError(f"expected real numbers, got {type(x).__name__} of dtype {a.dtype}")
    return a.astype(float, copy=False)


def real_scalar(x: Any, name: str = "x") -> float:
    """``x`` as a float: a single real number. ``TypeError`` for a value of another type, ``ValueError`` for an array of
    other than one element."""
    a = as_float(x)
    if a.size != 1:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    return float(a.reshape(()))


def finite_scalar(x: Any, name: str = "x") -> float:
    """``x`` as a finite float: a single real number that is neither infinite nor NaN. ``TypeError`` for a value of
    another type, ``ValueError`` for an array of other than one element or a non-finite number."""
    v = real_scalar(x, name)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}")
    return v


def tolerance(x: Any, name: str = "tol") -> float:
    """``x`` as a tolerance: a finite real number that is at least 0. ``TypeError`` for a value of another type,
    ``ValueError`` for a non-finite or negative number."""
    v = finite_scalar(x, name)
    if v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


def text(x: Any, name: str = "x") -> str:
    """``x`` itself if it is a ``str``; ``TypeError`` otherwise."""
    if not isinstance(x, str):
        raise TypeError(f"{name} must be a str, got {type(x).__name__}")
    return x


def flag(x: Any, name: str = "x") -> bool:
    """``x`` itself if it is a ``bool``; ``TypeError`` otherwise."""
    if not isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, got {type(x).__name__}")
    return bool(x)


def integer(x: Any, name: str = "x") -> int:
    """``x`` as an ``int`` if it is an integer (not a ``bool``); ``TypeError`` for another type."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(x).__name__}")
    return int(x)


def positive_integer(x: Any, name: str = "x") -> int:
    """``x`` as an ``int`` of at least 1; ``TypeError`` for a value that is not an integer, ``ValueError`` below 1."""
    v = integer(x, name)
    if v < 1:
        raise ValueError(f"{name} must be a positive integer, got {v}")
    return v


def non_negative_integer(x: Any, name: str = "x") -> int:
    """``x`` as an ``int`` of at least 0; ``TypeError`` for a value that is not an integer, ``ValueError`` below 0."""
    v = integer(x, name)
    if v < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {v}")
    return v


def vector(x: ArrayLike, n: int | tuple[int, ...], name: str = "x") -> NDArray[np.float64]:
    """``x`` as a float array of shape ``(n,)``, or of one of the lengths in the tuple ``n``.

    ``TypeError`` for a value that is not a number or a sequence of numbers, ``ValueError`` for any other shape.
    """
    a = as_float(x)
    sizes = n if isinstance(n, tuple) else (n,)
    if a.ndim != 1 or a.shape[0] not in sizes:
        wanted = " or ".join(map(str, sizes))
        raise ValueError(f"{name} must have {wanted} elements, got shape {a.shape}")
    return a


def planar_batch(x: ArrayLike, name: str = "x") -> NDArray[np.float64]:
    """``x`` as a float array whose last axis has at least two components (north and east, or east and north)."""
    a = as_float(x)
    if a.ndim < 1 or a.shape[-1] < 2:
        raise ValueError(f"{name} must have at least 2 components on its last axis, got shape {a.shape}")
    return a


def vector_batch(x: ArrayLike, n: int | tuple[int, ...], name: str = "x") -> NDArray[np.float64]:
    """``x`` as a float array whose last axis has ``n`` components (``(n,)`` or ``(N, n)``).

    ``TypeError`` for a value that is not a number or a sequence of numbers, ``ValueError`` for any other shape.
    """
    a = as_float(x)
    sizes = n if isinstance(n, tuple) else (n,)
    if a.ndim < 1 or a.shape[-1] not in sizes:
        wanted = " or ".join(map(str, sizes))
        raise ValueError(f"{name} must have {wanted} elements, got shape {a.shape}")
    return a


def matrix_batch(M: ArrayLike, rows: int, cols: int, name: str = "R") -> NDArray[np.float64]:
    """``M`` as a float array whose last two axes are ``rows`` x ``cols`` (one matrix or a stack)."""
    a = as_float(M)
    if a.ndim < 2 or a.shape[-2:] != (rows, cols):
        raise ValueError(f"{name} must be a {rows}x{cols} matrix, got {a.shape}")
    return a


def broadcast_batch(*items: tuple[NDArray[np.float64], int]) -> tuple[NDArray[np.float64], ...]:
    """Broadcast arrays to their common batch shape. Each item is ``(array, core_ndim)``: the trailing ``core_ndim``
    axes of the array belong to one sample (1 for a vector, 2 for a matrix, 0 for a scalar), all axes before them are
    batch axes. An array that already has the common batch shape is returned as it is, any other is expanded to a
    writable copy. ``ValueError`` if the batch shapes cannot be broadcast together."""
    batch = np.broadcast_shapes(*(a.shape[: a.ndim - c] for a, c in items))
    out = []
    for a, c in items:
        core = a.shape[a.ndim - c :]
        out.append(a if a.shape[: a.ndim - c] == batch else np.array(np.broadcast_to(a, batch + core)))
    return tuple(out)


def mat_vec(M: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """``M v`` for one matrix and vector, or for stacks of them (broadcast over the leading axes)."""
    return np.asarray(np.matmul(M, v[..., None])[..., 0])


def map_scalars(
    fn: Callable[..., tuple[Any, ...]], *args: ArrayLike, n_out: int, dtypes: tuple[Any, ...] | None = None
) -> tuple[Any, ...]:
    """Apply a scalar function, which returns ``n_out`` values, to every element of the broadcast arguments.

    Integer and boolean arguments are passed on as they are, all others as floats. Scalar arguments give a tuple of
    Python numbers; arrays of one shape ``s`` give a tuple of arrays of shape ``s`` (float unless ``dtypes`` says
    otherwise). The scalar function is the only implementation, so a batch equals its stacked single results bit
    for bit.
    """
    converted = []
    for a in args:
        arr = np.asarray(a)
        converted.append(arr if arr.dtype.kind in "iub" else as_float(arr))
    arrays = np.broadcast_arrays(*converted)
    shape = arrays[0].shape
    if shape == ():
        return tuple(fn(*(a.item() for a in arrays)))
    kinds = dtypes if dtypes is not None else (float,) * n_out
    out = [np.empty(shape, dtype=k) for k in kinds]
    for idx in np.ndindex(*shape):
        for k, value in enumerate(fn(*(a[idx].item() for a in arrays))):
            out[k][idx] = value
    return tuple(out)


def check_wrap(wrap: str) -> str:
    """``wrap`` itself if it is ``"signed"`` or ``"positive"`` (``ValueError`` otherwise, ``TypeError`` for a non-string)."""
    if not isinstance(wrap, str):
        raise TypeError(f"wrap must be 'signed' or 'positive', got {wrap!r}")
    if wrap not in ("signed", "positive"):
        raise ValueError(f"wrap must be 'signed' or 'positive', got {wrap!r}")
    return wrap
