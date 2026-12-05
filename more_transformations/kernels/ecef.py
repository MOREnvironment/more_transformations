"""Compile-ready plain forms of the Earth rotation rate, the transport rate and the radii of
curvature of ``ecef``.

Module-level functions of floats (``earth_rate_ned`` and ``transport_rate_ned`` return a
fixed-size float tuple), written only in the arithmetic ``numba.njit`` accepts. It is the one
implementation: ``ecef.earth_rate_ned`` and ``ecef.radii_of_curvature`` build their
results from them, so the numpy functions and these functions give the same
entries, bit for bit. ``transport_rate_ned`` has no public numpy twin.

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
* ``R_M = N (1 - e^2) / (1 - e^2 sin^2 mu)``, the meridian radius of curvature
  (Farrell 2008, eq. 2.6, p. 32).
* ``w_en^n = (v_E / (N + h), -v_N / (R_M + h), -v_E tan(mu) / (N + h))``, the
  rotation of the NED axes relative to the Earth-fixed axes of a vehicle at
  latitude ``mu``, height ``h`` above the ellipsoid, with NED velocity
  ``(v_N, v_E)`` (Farrell 2008, the transport rate, no equation number;
  derivation in ``transport_rate_ned``).

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, §2.1, p. 17;
  Table 2.2, p. 36.
- Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
  McGraw-Hill, New York. Ch. 2, eqs. 2.6-2.7, p. 32; Ch. 12, eq. 12.8, p. 433;
  the transport rate (no equation number).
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


# ----------------------------------------------------------------------
# Meridian radius of curvature
# ----------------------------------------------------------------------
@compile_ready
def meridian_radius(mu: Real) -> Real:
    """The meridian radius of curvature ``R_M(mu) = N (1 - e^2) / (1 - e^2
    sin^2 mu)`` [m] of the WGS-84 ellipsoid at geodetic latitude ``mu`` [rad],
    ``N`` the prime-vertical radius of ``prime_vertical_radius`` (a float, or a
    NumPy array outside compiled code). The one place this is written:
    ``ecef.radii_of_curvature`` returns it as its second result."""
    return prime_vertical_radius(mu) * ((1.0 - WGS84_E2) / (1.0 - WGS84_E2 * np.sin(mu) ** 2))  # (Farrell 2008, eq. 2.6, p. 32)


# ----------------------------------------------------------------------
# Transport rate in NED
# ----------------------------------------------------------------------
@compile_ready
def transport_rate_ned(mu: Real, h: Real, v_n: Real, v_e: Real) -> tuple[Real, Real, Real]:
    """
    The transport rate ``w_en^n`` [rad/s] in the NED axes: the angular velocity
    of the local NED frame relative to the Earth-fixed frame of a vehicle at
    geodetic latitude ``mu`` [rad] and height ``h`` [m] above the WGS-84
    ellipsoid with NED velocity ``v_n``, ``v_e`` [m/s]:
    ``(v_e / (N + h), -v_n / (R_M + h), -v_e tan(mu) / (N + h))``, ``(north,
    east, down)`` components, ``N = prime_vertical_radius(mu)`` and ``R_M =
    meridian_radius(mu)``. The down velocity does not enter. Zero velocity
    gives zeros. ``tan(mu)`` is unbounded at the poles, where the NED axes are
    singular (the latitude and longitude rates are undefined there).

    Derivation. Along a path at speed ``(v_n, v_e)`` the latitude and longitude
    change as ``mu_dot = v_n / (R_M + h)`` and ``lambda_dot = v_e / ((N + h)
    cos mu)`` (arc length per radian of the meridian and of the parallel,
    whose radius is ``(N + h) cos mu``). The NED frame follows the surface: it
    turns about the Earth's polar axis at ``lambda_dot``, which in NED is
    ``lambda_dot (cos mu, 0, -sin mu)``, the direction of ``earth_rate_ned``
    (Farrell 2008, eq. 12.8, p. 433), and about the local east axis at
    ``-mu_dot`` (moving north tips the down axis forward, a turn about
    ``-east``). Hence ``w_en^n = (lambda_dot cos mu, -mu_dot, -lambda_dot sin
    mu)``, which is the form above, without a division by ``cos mu``.
    Add ``earth_rate_ned(mu)`` for ``w_in^n = w_ie^n + w_en^n``.
    """
    n_h = prime_vertical_radius(mu) + h
    m_h = meridian_radius(mu) + h
    return (  # (Farrell 2008, the transport rate, no equation number)
        v_e / n_h,
        -v_n / m_h,
        -v_e * np.tan(mu) / n_h,
    )
