"""CasADi form of `more_transformations.utm`: UTM for a given zone.

Same names and signatures as the NumPy module, for one point at a time.
A graph cannot pick the zone from a symbolic longitude: ``from_llh`` needs
``zone`` and returns ``(northing, easting)`` only. See the NumPy module for
the equations and the references.

References
----------
.. [1] Snyder, J. P. (1987). *Map Projections: A Working Manual*. U.S.
   Geological Survey Professional Paper 1395. Chapter 3, eqs. 3-21, 3-24,
   3-26, pp. 17, 61, 63; chapter 8, pp. 57-58, eqs. 8-9 to 8-25, 4-20, 7-19 as
   restated there, pp. 61-64.
.. [2] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eq. 2.88, p. 36.
.. [3] Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
   McGraw-Hill, New York. Eqs. 2.6-2.7, p. 32.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.ecef import _prime_vertical_radius
from more_transformations.casadi.utils import (
    _check_unit,
    _flag,
    _integer,
    _real,
    _wrap_pm_180,
    _wrap_pm_pi,
)
from more_transformations.constants import DEG as _DEG
from more_transformations.constants import (
    UTM_FALSE_EASTING,
    UTM_FALSE_NORTHING_SOUTH,
    UTM_K0,
    WGS84_A,
    WGS84_E2,
    WGS84_EP2,
)

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike

__all__ = ["from_llh", "to_llh", "distance"]


def _central_meridian_deg(zone: int) -> float:
    return (zone - 1) * 6.0 - 180.0 + 3.0  # halfway between the bounding meridians (Snyder 1987, pp. 57-58)


def _meridional_arc(lat_rad: CasadiLike) -> Casadi:
    """Meridional arc length ``M(phi)`` (Snyder 1987, eq. 3-21, p. 61)."""
    e2 = WGS84_E2
    e4 = e2 * e2
    e6 = e4 * e2
    return WGS84_A * (
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * ca.sin(2.0 * lat_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * ca.sin(4.0 * lat_rad)
        - (35.0 * e6 / 3072.0) * ca.sin(6.0 * lat_rad)
    )


def from_llh(
    lat: CasadiLike, lon: CasadiLike, *, unit: str = "deg", zone: int | None = None
) -> tuple[Casadi, Casadi]:
    """Geodetic coordinates to UTM northing and easting in a given zone.

    Parameters
    ----------
    lat, lon : SX, MX, DM or float
        Latitude and longitude in ``unit``.
    unit : {"deg", "rad"}, optional
    zone : int
        UTM zone, 1 to 60. Required: a graph cannot pick it from the longitude
        (use the NumPy `more_transformations.utm.from_llh` to find it).

    Returns
    -------
    northing, easting : SX, MX or DM
        [m]. The southern hemisphere (``lat < 0``) gets the false northing.

    Raises
    ------
    ValueError
        If ``zone`` is missing or outside 1..60, or ``unit`` is invalid.

    Notes
    -----
    Twin of `more_transformations.utm.from_llh`. Differences: ``zone`` is
    required; the result has two elements (the zone is the argument, and the
    hemisphere is not returned). Snyder (1987), eqs. 8-9 and 8-10, p. 61.

    References
    ----------
    .. [1] Snyder (1987), eqs. 8-9, 8-10, 8-13 to 8-15, pp. 57-61.
    """
    if zone is None:
        raise ValueError("the CasADi utm.from_llh needs zone=; find it with the NumPy utm.from_llh")
    zone = _integer(zone, "zone")
    if not 1 <= zone <= 60:
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    _check_unit(unit)
    lat, lon = _real(lat), _real(lon)
    if unit == "rad":
        lat, lon = lat / _DEG, lon / _DEG
    lon = _wrap_pm_180(lon)  # (-180, 180]
    lon = lon - 360.0 * (lon == 180.0)  # [-180, 180): 180 becomes -180
    lon0 = _central_meridian_deg(zone) * _DEG
    mu, lam = lat * _DEG, lon * _DEG
    cos_lat, tan_lat = ca.cos(mu), ca.tan(mu)
    N = _prime_vertical_radius(mu)
    T = tan_lat**2
    C = WGS84_EP2 * cos_lat**2
    A = _wrap_pm_pi(lam - lon0) * cos_lat  # wrapped, for a forced zone across the date line
    M = _meridional_arc(mu)
    easting = UTM_K0 * N * (
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * WGS84_EP2) * A**5 / 120.0
    ) + UTM_FALSE_EASTING
    northing = UTM_K0 * (
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * WGS84_EP2) * A**6 / 720.0
        )
    )
    northing = northing + ca.if_else(lat >= 0.0, 0.0, UTM_FALSE_NORTHING_SOUTH)
    return northing, easting


def to_llh(
    northing: CasadiLike, easting: CasadiLike, zone: int, north: bool, *, unit: str = "deg"
) -> tuple[Casadi, Casadi]:
    """UTM coordinates in a given zone and hemisphere to geodetic coordinates.

    Parameters
    ----------
    northing, easting : SX, MX, DM or float
        [m].
    zone : int
        UTM zone, 1 to 60.
    north : bool
        True for the northern hemisphere.
    unit : {"deg", "rad"}, optional
        Unit of the returned angles.

    Returns
    -------
    lat, lon : SX, MX or DM
        In ``unit``.

    Raises
    ------
    ValueError
        If ``zone`` is outside 1..60 or ``unit`` is invalid.

    Notes
    -----
    Twin of `more_transformations.utm.to_llh`. ``zone`` and ``north`` are
    Python values, not graph symbols. Snyder (1987), eqs. 8-17 to 8-25, pp. 63-64.

    References
    ----------
    .. [1] Snyder (1987), eqs. 8-17 to 8-25, 3-24, 3-26, 7-19, pp. 63-64.
    """
    zone = _integer(zone, "zone")
    north = _flag(north, "north")
    if not 1 <= zone <= 60:
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    _check_unit(unit)
    northing, easting = _real(northing), _real(easting)
    e2, ep2, a, k0 = WGS84_E2, WGS84_EP2, WGS84_A, UTM_K0
    y = northing - (0.0 if north else UTM_FALSE_NORTHING_SOUTH)
    x = easting - UTM_FALSE_EASTING
    lon0 = _central_meridian_deg(zone) * _DEG
    M = y / k0  # (eq. 8-20, M0 = 0)
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))
    e1 = (1.0 - math.sqrt(1.0 - e2)) / (1.0 + math.sqrt(1.0 - e2))
    lat1 = mu + (  # footpoint latitude (eq. 3-26)
        (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * ca.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * ca.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * ca.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * ca.sin(8.0 * mu)
    )
    sin1, cos1, tan1 = ca.sin(lat1), ca.cos(lat1), ca.tan(lat1)
    C1 = ep2 * cos1**2
    T1 = tan1**2
    N1 = _prime_vertical_radius(lat1)
    R1 = a * (1.0 - e2) / (1.0 - e2 * sin1**2) ** 1.5
    D = x / (N1 * k0)
    lat = lat1 - (N1 * tan1 / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon = _wrap_pm_pi(lon0 + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cos1)
    if unit == "rad":
        return lat, lon
    return lat / _DEG, lon / _DEG


def distance(
    northing: CasadiLike,
    easting: CasadiLike,
    zone: int,
    north: bool,
    northing0: CasadiLike,
    easting0: CasadiLike,
    zone0: int,
    north0: bool,
) -> Casadi:
    """Planar distance between two UTM points of the same zone and hemisphere.

    The grid scale factor is not applied.

    Parameters
    ----------
    northing, easting : SX, MX, DM or float
        The point [m].
    zone : int
    north : bool
    northing0, easting0 : SX, MX, DM or float
        The reference [m].
    zone0 : int
    north0 : bool

    Returns
    -------
    SX, MX or DM
        Distance [m].

    Raises
    ------
    ValueError
        If the zones or the hemispheres differ.

    Notes
    -----
    Twin of `more_transformations.utm.distance`.
    """
    zone, zone0 = _integer(zone, "zone"), _integer(zone0, "zone0")
    north, north0 = _flag(north, "north"), _flag(north0, "north0")
    northing, easting, northing0, easting0 = (_real(v) for v in (northing, easting, northing0, easting0))
    if zone != zone0 or north != north0:
        raise ValueError(
            "the two UTM points must be in the same zone and hemisphere "
            f"(got zone {zone}/{zone0}, north {north}/{north0})"
        )
    return ca.sqrt((northing0 - northing) ** 2 + (easting0 - easting) ** 2)


class UTM:
    """Namespace of the functions of `more_transformations.casadi.utm`."""

    from_llh = staticmethod(from_llh)
    to_llh = staticmethod(to_llh)
    distance = staticmethod(distance)
