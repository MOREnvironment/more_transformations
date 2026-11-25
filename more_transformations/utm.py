"""Universal Transverse Mercator (UTM) projection on the WGS-84 ellipsoid.

Zone-aware conversion implemented from the standard transverse Mercator
series. Latitude and longitude are in degrees (radians with ``unit="rad"``).

The standard zone formula is used everywhere: the Norway (32V) and Svalbard
zone exceptions are not applied. The series is accurate to well under a
centimetre within a zone (``|dlambda| <= 3`` degrees from the central
meridian).

Equations:

* UTM zones 1-60, each 6 degrees wide, numbered east from 180 degrees; central
  meridian halfway between the bounding meridians; latitudes 80 S to 84 N;
  scale ``k0 = 0.9996`` on the central meridian; origin at the Equator on the
  central meridian with ``x = 500 000 m``, ``y = 0`` (north) or
  ``y = 10 000 000 m`` (south) (Snyder 1987, pp. 57-58).
* Meridional arc ``M(phi)`` (Snyder 1987, eq. 3-21, pp. 17, 61).
* Forward series: ``x = k0 N [A + (1 - T + C) A^3/6 + ...]``, ``y = k0 [M -
  M0 + N tan phi (A^2/2 + ...)]`` with ``T = tan^2 phi``, ``C = e'^2 cos^2
  phi``, ``A = (lambda - lambda0) cos phi`` and ``M0 = 0`` (the origin is on
  the Equator) (Snyder 1987, eqs. 8-9, 8-10, 8-13 to 8-15, p. 61); ``N`` is
  the prime-vertical radius (Snyder 1987, eq. 4-20, p. 61; Fossen 2011,
  eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32).
* Inverse: ``M = y / k0`` (Snyder 1987, eq. 8-20, p. 63, with ``M0 = 0``),
  ``mu`` (eq. 7-19, p. 63), ``e1`` (eq. 3-24, p. 63), the footpoint latitude
  ``phi1`` (eq. 3-26, p. 63), ``C1, T1, N1, R1, D`` (eqs. 8-21 to 8-25,
  p. 64; ``R1`` also Farrell 2008, eq. 2.6, p. 32), then ``phi`` and
  ``lambda`` (eqs. 8-17, 8-18, p. 63).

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
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from more_transformations._shapes import as_float as _as_float, integer as _integer, map_scalars
from more_transformations._units import check_unit as _check_unit, from_rad as _from_rad
from more_transformations.constants import (
    UTM_FALSE_EASTING,
    UTM_FALSE_NORTHING_SOUTH,
    UTM_K0,
    WGS84_A,
    WGS84_E2,
    WGS84_EP2,
)
from more_transformations.kernels import prime_vertical_radius as _prime_vertical_radius, ssa, ssa_deg

__all__ = ["from_llh", "to_llh", "distance"]


def _zone_central_meridian_deg(zone: int) -> float:
    return (zone - 1) * 6.0 - 180.0 + 3.0  # (Snyder 1987, pp. 57-58: halfway between the bounding meridians)


def _meridional_arc(lat_rad: float) -> float:
    """Meridional arc length ``M(phi)`` (Snyder 1987, eq. 3-21, p. 61)."""
    e2 = WGS84_E2
    e4 = e2 * e2
    e6 = e4 * e2
    return WGS84_A * (  # (Snyder 1987, eq. 3-21, p. 61)
        (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * np.sin(2.0 * lat_rad)
        + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * np.sin(4.0 * lat_rad)
        - (35.0 * e6 / 3072.0) * np.sin(6.0 * lat_rad)
    )


def _from_llh_one(lat: float, lon: float, unit: str, zone: int | None) -> tuple[float, float, int, bool]:
    """`from_llh` for one point."""
    if unit == "rad":
        lat, lon = float(np.degrees(lat)), float(np.degrees(lon))
    if not math.isfinite(lon):  # int(nan) would fail below with an unrelated message, and a given zone would return NaN
        raise ValueError(f"lon must be finite, got {lon}")
    if not -80.0 <= lat <= 84.0:  # UTM domain (Snyder 1987, p. 57); False for a NaN lat too
        raise ValueError(f"Latitude {lat} outside UTM domain [-80, 84] deg")

    lon = float(ssa_deg(lon))  # to (-180, 180]; 180 becomes -180 below
    lon = -180.0 if lon == 180.0 else lon
    if zone is None:
        zone = int((lon + 180.0) / 6.0) + 1  # zones of 6 deg numbered east from 180 deg (Snyder 1987, p. 57)
        zone = min(zone, 60)  # keeps zone 60 if rounding gives lon = 180
    elif not 1 <= zone <= 60:
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")
    lon0 = np.radians(_zone_central_meridian_deg(zone))

    lat_r = np.radians(lat)
    lon_r = np.radians(lon)

    cos_lat, tan_lat = np.cos(lat_r), np.tan(lat_r)
    N = _prime_vertical_radius(lat_r)  # (Snyder 1987, eq. 4-20, p. 61; Fossen 2011, eq. 2.88, p. 36)
    T = tan_lat**2  # (Snyder 1987, eq. 8-13, p. 61)
    C = WGS84_EP2 * cos_lat**2  # (Snyder 1987, eq. 8-14, p. 61)
    A = ssa(lon_r - lon0) * cos_lat  # (Snyder 1987, eq. 8-15, p. 61); wrapped to (-pi, pi] for a forced zone across the date line
    M = _meridional_arc(lat_r)  # (Snyder 1987, eq. 3-21, p. 61)

    # false easting added after (8-9) (Snyder 1987, p. 63; x = 500 000 m at the origin, p. 58)
    easting = UTM_K0 * N * (  # (Snyder 1987, eq. 8-9, p. 61)
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * WGS84_EP2) * A**5 / 120.0
    ) + UTM_FALSE_EASTING

    northing = UTM_K0 * (  # (Snyder 1987, eq. 8-10, p. 61; M0 = 0: origin on the Equator, p. 58)
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * WGS84_EP2) * A**6 / 720.0
        )
    )

    north_hemisphere = lat >= 0.0
    if not north_hemisphere:
        northing += UTM_FALSE_NORTHING_SOUTH  # (Snyder 1987, p. 58: y = 10 000 000 m at the origin, south)

    return float(northing), float(easting), zone, north_hemisphere


def from_llh(
    lat: ArrayLike, lon: ArrayLike, *, unit: str = "deg", zone: int | None = None
) -> tuple[Any, Any, Any, Any]:
    """WGS-84 geodetic coordinates to UTM.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        Geodetic latitude and longitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat`` and ``lon``.
    zone : int, optional
        Force the zone (1 to 60) instead of the one the longitude falls in,
        for instance to read a grid of another zone (the national grids of
        Norway use zone 33 from 6 E to 24 E). The series is then evaluated
        about the central meridian of that zone; against the exact transverse Mercator projection the error is
        below 1 cm up to 9 degrees from it at 63 N, and it is not meant for
        farther.

    Returns
    -------
    northing, easting, zone, north : float, float, int, bool or numpy.ndarray, shape (N,)
        Northing and easting [m], the zone (1 to 60) and ``True`` for the
        northern hemisphere.

    Raises
    ------
    ValueError
        If ``unit`` is invalid, ``lon`` is NaN or infinite (the error names ``lon``), the latitude is
        NaN, infinite or outside [-80, 84] degrees, or ``zone`` is outside 1 to 60.

    References
    ----------
    .. [1] Snyder (1987), eqs. 8-9, 8-10, 8-13 to 8-15, pp. 57-61.

    Examples
    --------
    >>> from more_transformations import utm
    >>> northing, easting, zone, north = utm.from_llh(63.4, 10.4)
    >>> round(northing, 1), round(easting, 1), zone, north
    (7030921.4, 569937.4, 32, True)
    """
    _check_unit(unit)
    if zone is not None:
        zone = _integer(zone, "zone")
    return map_scalars(
        lambda la, lo: _from_llh_one(la, lo, unit, zone), lat, lon, n_out=4, dtypes=(float, float, int, bool)
    )


def _to_llh_one(northing: float, easting: float, zone: int, north: bool, unit: str) -> tuple[float, float]:
    """`to_llh` for one point."""
    if not 1 <= zone <= 60:
        raise ValueError(f"UTM zone must be in 1..60, got {zone}")

    # false northing and easting removed before the inverse (Snyder 1987, p. 64)
    y = northing - (0.0 if north else UTM_FALSE_NORTHING_SOUTH)  # (Snyder 1987, pp. 58, 64)
    x = easting - UTM_FALSE_EASTING  # (Snyder 1987, pp. 58, 64)
    lon0 = np.radians(_zone_central_meridian_deg(zone))

    e2, ep2 = WGS84_E2, WGS84_EP2
    # footpoint latitude (Snyder 1987, eqs. 8-20, 7-19, 3-24, 3-26, p. 63)
    M = y / UTM_K0  # (Snyder 1987, eq. 8-20, p. 63, with M0 = 0)
    mu = M / (WGS84_A * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))  # (eq. 7-19, p. 63)
    e1 = (1.0 - np.sqrt(1.0 - e2)) / (1.0 + np.sqrt(1.0 - e2))  # (eq. 3-24, p. 63)
    lat1 = mu + (  # (eq. 3-26, p. 63)
        (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * np.sin(8.0 * mu)
    )

    sin1, cos1, tan1 = np.sin(lat1), np.cos(lat1), np.tan(lat1)
    C1 = ep2 * cos1**2  # (Snyder 1987, eq. 8-21, p. 64)
    T1 = tan1**2  # (eq. 8-22, p. 64)
    N1 = _prime_vertical_radius(lat1)  # (eq. 8-23, p. 64; Fossen 2011, eq. 2.88, p. 36)
    R1 = WGS84_A * (1.0 - e2) / (1.0 - e2 * sin1**2) ** 1.5  # (eq. 8-24, p. 64; Farrell 2008, eq. 2.6, p. 32)
    D = x / (N1 * UTM_K0)  # (eq. 8-25, p. 64)

    lat = lat1 - (N1 * tan1 / R1) * (  # (eq. 8-17, p. 63)
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2)
        * D**6 / 720.0
    )
    lon = ssa(lon0 + (  # (eq. 8-18, p. 63); wrapped to (-pi, pi]
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2)
        * D**5 / 120.0
    ) / cos1)

    return float(_from_rad(lat, unit)), float(_from_rad(lon, unit))


def to_llh(
    northing: ArrayLike, easting: ArrayLike, zone: ArrayLike, north: ArrayLike, *, unit: str = "deg"
) -> tuple[Any, Any]:
    """UTM coordinates to WGS-84 geodetic coordinates.

    Parameters
    ----------
    northing, easting : float or array_like, shape (N,)
        UTM coordinates [m].
    zone : int or array_like, shape (N,)
        UTM zone, 1 to 60.
    north : bool or array_like, shape (N,)
        ``True`` for the northern hemisphere.
    unit : {"deg", "rad"}, optional
        Unit of the returned latitude and longitude.

    Returns
    -------
    lat, lon : float or numpy.ndarray, shape (N,)
        Geodetic latitude and longitude, in ``unit``; the longitude is in
        (-180, 180] degrees or (-pi, pi] radians.

    Raises
    ------
    ValueError
        If ``unit`` is invalid or ``zone`` is outside 1 to 60.

    Notes
    -----
    Domain of validity. The inverse is Snyder's series (eqs. 8-17 to 8-25), truncated after the terms in
    ``D^6`` with ``D = x / (N1 k0)``, the easting offset from the central meridian in units of the radius of
    curvature, so its error grows with a high power of the distance from the central meridian. Inside the zone
    (3 degrees of longitude either side of the central meridian) the round trip with `from_llh`, whose series
    is truncated alike, closes to better than 1 mm between the Equator and 80 N. At 6 degrees it is about
    5 cm at 63 N, at 9 degrees about 1 m, at 20 degrees up to 250 m, and at 45 degrees up to 200 km;
    much farther out the series diverges and returns meaningless latitudes (a forced zone about 150 degrees
    from the point gives latitudes of order 1e8 degrees). No error is raised for such input: keep
    the zone to the one the coordinates were made in. Refusing it would change the result for
    coordinates the caller may already rely on, so this is documented only.

    References
    ----------
    .. [1] Snyder (1987), eqs. 8-17 to 8-25, 3-24, 3-26, 7-19, pp. 63-64.

    Examples
    --------
    >>> from more_transformations import utm
    >>> lat, lon = utm.to_llh(7030921.371, 569937.3816, 32, True)
    >>> round(lat, 6), round(lon, 6)
    (63.4, 10.4)
    """
    _check_unit(unit)
    return map_scalars(
        lambda n, e, z, nh: _to_llh_one(n, e, z, nh, unit), northing, easting, zone, north, n_out=2
    )


def distance(
    northing: ArrayLike,
    easting: ArrayLike,
    zone: ArrayLike,
    north: ArrayLike,
    northing0: ArrayLike,
    easting0: ArrayLike,
    zone0: ArrayLike,
    north0: ArrayLike,
) -> Any:
    """Planar distance between two UTM coordinates of the same zone and hemisphere.

    The scale factor of the projection is not applied.

    Parameters
    ----------
    northing, easting : float or array_like, shape (N,)
        The point [m].
    zone : int or array_like, shape (N,)
        Zone of the point.
    north : bool or array_like, shape (N,)
        Hemisphere of the point, ``True`` for north.
    northing0, easting0 : float or array_like, shape (N,)
        The reference [m].
    zone0 : int or array_like, shape (N,)
        Zone of the reference.
    north0 : bool or array_like, shape (N,)
        Hemisphere of the reference.

    Returns
    -------
    float
        Euclidean distance on the grid [m].

    Raises
    ------
    ValueError
        If the two coordinates are in different zones or hemispheres.

    Examples
    --------
    >>> from more_transformations import utm
    >>> utm.distance(100.0, 500000.0, 32, True, 0.0, 500300.0, 32, True)
    316.22776601683796
    """
    zone, zone0, north, north0 = (_as_float(v) for v in (zone, zone0, north, north0))
    if np.any(zone != zone0) or np.any(north != north0):
        raise ValueError(
            "UTM distance requires both coordinates in the same zone and "
            f"hemisphere (got zone {zone.tolist()}/{zone0.tolist()}, "
            f"north {north.tolist()}/{north0.tolist()})"
        )
    d = np.hypot(_as_float(northing) - _as_float(northing0), _as_float(easting) - _as_float(easting0))
    shape = np.broadcast_shapes(d.shape, zone.shape, zone0.shape, north.shape, north0.shape)  # the zones and hemispheres are data too
    if shape != d.shape:
        d = np.array(np.broadcast_to(d, shape))
    return float(d) if d.ndim == 0 else d  # Euclidean distance on the grid


class UTM:
    """Namespace of the functions of `more_transformations.utm`."""

    from_llh = staticmethod(from_llh)
    to_llh = staticmethod(to_llh)
    distance = staticmethod(distance)
