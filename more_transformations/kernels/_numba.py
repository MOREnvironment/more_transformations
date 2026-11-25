"""Numba extension hook: registers the kernels with ``register_jitable``.

Numba calls ``register()`` through the ``numba_extensions`` entry point the
first time it is used, so that a function compiled with ``numba.njit`` can call
any kernel without compiling each one. Importing ``more_transformations``
never imports Numba.
"""

from __future__ import annotations


def register() -> None:
    """Apply ``numba.extending.register_jitable`` to every marked kernel."""
    try:
        from numba.extending import register_jitable
    except ImportError:  # Numba is not installed: the kernels stay plain Python
        return

    import more_transformations.kernels  # noqa: F401  (defines the kernels)
    from more_transformations.kernels._compile_ready import marked_functions

    for fn in marked_functions():
        register_jitable(fn)
