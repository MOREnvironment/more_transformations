"""Compile-ready plain forms of the Earth rotation rate and the prime-vertical radius of
``ecef``.

Module-level functions of one float (``earth_rate_ned`` returns a fixed-size
float tuple), written only in the arithmetic ``numba.njit`` accepts. It is the one
implementation: ``ecef.earth_rate_ned`` builds its array from it, so the
numpy function and this function give the same entries, bit for bit.

Frames: the local NED axes ``{n}`` at geodetic latitude ``mu`` (x north,
y east, z down) (Fossen 2011, §2.1, p. 17).

Equations (keys in References):

* ``N = a / sqrt(1 - e^2 sin^2 mu)``, the prime-vertical radius of curvature
  (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32), with ``a`` and
  ``e^2`` of ``constants.py``.
* ``w_ie^n = w_e [cos mu, 0, -sin mu]``, the Earth's rotation relative to
  inertial space in the NED axes at latitude ``mu`` (Farrell 2008, eq. 12.8,
  p. 433, the fixed tangent frame at the latitude ``mu``); ``w_e`` the WGS-84
  rate ``WGS84_OMEGA_E`` of ``constants.py`` (Fossen 2011, Table 2.2, p. 36).
  The transport rate of a moving frame is not included.

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, §2.1, p. 17;
  Table 2.2, p. 36.
- Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
  McGraw-Hill, New York. Ch. 12, eq. 12.8, p. 433.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from more_transformations.constants import WGS84_A, WGS84_E2, WGS84_OMEGA_E
from more_transformations.kernels._compile_ready import compile_ready

if TYPE_CHECKING:
    from more_transformations.kernels._compile_ready import Real


# ----------------------------------------------------------------------
# Earth rotation rate in NED
# ----------------------------------------------------------------------
@compile_ready
def earth_rate_ned(mu: Real) -> tuple[Real, Real, Real]:
    """The Earth's rotation rate relative to inertial space in the local NED
    axes at geodetic latitude ``mu`` [rad]: ``(north, east, down)`` [rad/s],
    ``w_e (cos mu, 0, -sin mu)``. A scalar latitude; the east entry is the
    float ``0.0``."""
    return (  # (Farrell 2008, eq. 12.8, p. 433)
        WGS84_OMEGA_E * np.cos(mu),
        0.0,
        WGS84_OMEGA_E * -np.sin(mu),
    )


# ----------------------------------------------------------------------
# Prime-vertical radius of curvature
# ----------------------------------------------------------------------
@compile_ready
def prime_vertical_radius(mu: Real) -> Real:
    """The prime-vertical radius of curvature ``N(mu) = a / sqrt(1 - e^2
    sin^2 mu)`` [m] of the WGS-84 ellipsoid at geodetic latitude ``mu`` [rad]
    (a float, or a NumPy array outside compiled code). The one place this is
    written: the ECEF, flat-Earth and UTM modules all call it."""
    return WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(mu) ** 2)  # (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32; Snyder 1987, eq. 4-20, p. 61)
