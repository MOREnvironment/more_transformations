"""Marking of the plain functions of ``kernels`` for Numba.

``compile_ready(fn)`` records ``fn`` in a list and returns it unchanged; it
never imports Numba. The registration with ``numba.extending.register_jitable``
is done by ``more_transformations.kernels._numba.register``, which Numba itself
calls through the ``numba_extensions`` entry point when it is first used. A
plain Python call never goes through Numba: the result is the one NumPy
gives, bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any, TypeAlias, TypeVar

    # A float inside compiled code; a float or a NumPy array of floats when a kernel is
    # called from Python. Left as ``Any`` for the checker, as a union of the two would
    # make every arithmetic expression of a kernel an error.
    Real: TypeAlias = Any
    _F = TypeVar("_F", bound=Callable[..., Any])

_REGISTRY: list[Callable[..., Any]] = []


def compile_ready(fn: _F) -> _F:
    """Mark ``fn`` for calls from Numba-compiled code; return ``fn`` unchanged."""
    _REGISTRY.append(fn)
    return fn


def marked_functions() -> tuple[Callable[..., Any], ...]:
    """The functions marked with ``compile_ready``, in definition order."""
    return tuple(_REGISTRY)
