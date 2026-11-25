"""Angle-unit helpers shared by the geodetic modules (private)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations._shapes import as_float


def check_unit(unit: str) -> None:
    """Raise ``ValueError`` unless ``unit`` is ``"deg"`` or ``"rad"``."""
    if unit not in ("deg", "rad"):
        raise ValueError("Unit must be 'deg' or 'rad'.")


def to_rad(angle: ArrayLike, unit: str) -> np.float64 | NDArray[np.float64]:
    """Angle in ``unit`` to radians."""
    check_unit(unit)
    angle = as_float(angle)
    return np.radians(angle) if unit == "deg" else angle


def from_rad(angle: ArrayLike, unit: str) -> Any:
    """Angle in radians to ``unit``."""
    check_unit(unit)
    return np.degrees(angle) if unit == "deg" else angle
