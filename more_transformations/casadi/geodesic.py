"""CasADi form of `more_transformations.geodesic`: the sphere model only.

Same names and signatures as the NumPy module, for one point at a time.
``model="wgs84"`` is not available here and raises ``ValueError``;
``decimal_to_dms`` and ``decimal_to_dm`` are display formatting and have no
graph form. See the NumPy module for the equations and the references.

References
----------
.. [1] Snyder, J. P. (1987). *Map Projections: A Working Manual*. U.S.
   Geological Survey Professional Paper 1395. Eqs. 5-3a, 5-4b, 5-5, 5-6,
   pp. 30-31.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.utils import (
    _check_wrap,
    _from_rad,
    _number,
    _scalar,
    _scalars,
    _to_rad,
    _wrap_0_360,
    _wrap_pm_180,
    _wrap_pm_pi,
    floor_mod,
)
from more_transformations.constants import DEG as _DEG
from more_transformations.constants import EARTH_RADIUS_M

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike

__all__ = ["bearing_and_range", "destination", "dms_to_decimal"]


def _check_radius(radius: float) -> float:
    """The sphere radius as a float: ``TypeError`` for a non-number, ``ValueError`` unless positive and finite."""
    radius = _number(radius)
    if not (radius > 0.0 and math.isfinite(radius)):
        raise ValueError(f"radius must be positive, got {radius:g}")
    return radius


def _check_sphere(model: str, unit: str) -> None:
    if model == "wgs84":
        raise ValueError("the CasADi geodesic supports model='sphere' only")
    if model != "sphere":
        raise ValueError(f"model must be 'sphere' or 'wgs84', got {model!r}")
    if unit not in ("deg", "rad"):
        raise ValueError("Unit must be 'deg' or 'rad'.")


def _normalize_bearing_rad(theta: CasadiLike) -> Casadi:
    """Normalise to [0, 2 pi)."""
    return floor_mod(theta + 2 * math.pi, 2 * math.pi)


def _normalize_lon_deg(lon: CasadiLike) -> Casadi:
    """Normalise to [-180, 180)."""
    return floor_mod(lon + 540.0, 360.0) - 180.0


def _coincident(lat: CasadiLike, lon: CasadiLike, lat0: CasadiLike, lon0: CasadiLike) -> Casadi:
    """Whether two points (degrees) are the same: equal latitudes and longitudes modulo 360, or one pole."""
    same_lon = ca.fmod(lon - lon0, 360.0) == 0
    return ca.logic_and(lat == lat0, ca.logic_or(ca.fabs(lat) == 90.0, same_lon))


def _distance_and_bearing_rad(
    phi1: CasadiLike, lam1: CasadiLike, phi2: CasadiLike, lam2: CasadiLike, radius: float
) -> tuple[Casadi, Casadi]:
    """Great-circle distance [m] and initial bearing [rad, [0, 2 pi)] from point 1 to point 2 (radians)."""
    dphi = phi2 - phi1  # (Snyder 1987, eq. 5-3a, p. 30)
    dlam = lam2 - lam1
    a = ca.sin(dphi / 2) ** 2 + ca.cos(phi1) * ca.cos(phi2) * ca.sin(dlam / 2) ** 2
    a = ca.fmin(1.0, ca.fmax(0.0, a))  # keeps sqrt(a), sqrt(1 - a) real under round-off
    c = 2 * ca.atan2(ca.sqrt(a), ca.sqrt(1 - a))
    y = ca.sin(dlam) * ca.cos(phi2)  # (Snyder 1987, eq. 5-4b, p. 30)
    x = ca.cos(phi1) * ca.sin(phi2) - ca.sin(phi1) * ca.cos(phi2) * ca.cos(dlam)
    return radius * c, _normalize_bearing_rad(ca.atan2(y, x))


def _destination_deg(
    lat: CasadiLike, lon: CasadiLike, bearing_rad: CasadiLike, distance: CasadiLike, radius: float
) -> tuple[Casadi, Casadi]:
    """Destination (lat, lon) in degrees from a start in degrees, a bearing in radians and a distance."""
    phi1, lam1 = lat * _DEG, lon * _DEG
    delta = distance / radius  # arc angle (Snyder 1987, eqs. 5-5, 5-6, p. 31)
    theta = bearing_rad
    sin_phi2 = ca.sin(phi1) * ca.cos(delta) + ca.cos(phi1) * ca.sin(delta) * ca.cos(theta)
    sin_phi2 = ca.fmin(1.0, ca.fmax(-1.0, sin_phi2))  # keeps the asin argument in [-1, 1]
    phi2 = ca.asin(sin_phi2)
    y = ca.sin(theta) * ca.sin(delta) * ca.cos(phi1)
    x = ca.cos(delta) - ca.sin(phi1) * sin_phi2
    lam2 = lam1 + ca.atan2(y, x)
    return phi2 / _DEG, _normalize_lon_deg(lam2 / _DEG)


def bearing_and_range(
    lat: CasadiLike,
    lon: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    *,
    model: str = "sphere",
    radius: float = EARTH_RADIUS_M,
    unit: str = "deg",
    wrap: str = "signed",
) -> tuple[Casadi, Casadi]:
    """Initial bearing and great-circle distance from a reference to a point.

    Parameters
    ----------
    lat, lon : SX, MX, DM or float
        The point, in ``unit``.
    lat0, lon0 : SX, MX, DM or float
        The reference, in ``unit``.
    model : {"sphere"}, optional
        ``"wgs84"`` raises ``ValueError`` (the sphere model only).
    radius : float, optional
        Sphere radius [m].
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes and of the returned bearing.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in ``(-180, 180]`` degrees or ``(-pi, pi]`` radians,
        ``"positive"`` in ``[0, 360)`` or ``[0, 2 pi)``.

    Returns
    -------
    bearing, range : SX, MX or DM
        Initial bearing at the reference, clockwise from north, in ``(-180, 180]``
        degrees or ``(-pi, pi]`` radians (``wrap="signed"``) or ``[0, 360)`` degrees or
        ``[0, 2 pi)`` radians, and the distance [m].

    Raises
    ------
    ValueError
        If ``model``, ``unit`` or ``wrap`` is invalid, or ``model="wgs84"``.
        Also if an argument is not a scalar or ``radius`` is not positive.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.geodesic.bearing_and_range`; sphere model
    only. Snyder (1987), eqs. 5-3a and 5-4b, p. 30. Two points are coincident
    when their latitudes are equal and their longitudes are equal modulo 360
    degrees, or when both are at the same pole whatever their longitudes; the
    bearing and the range of coincident points are both 0.

    References
    ----------
    .. [1] Snyder (1987), eqs. 5-3a and 5-4b, p. 30.

    Examples
    --------
    >>> from more_transformations.casadi import geodesic
    >>> bearing, rng = geodesic.bearing_and_range(1.0, 0.0, 0.0, 0.0)
    >>> round(float(bearing), 6), round(float(rng))
    (0.0, 111195)
    """
    _check_sphere(model, unit)
    _check_wrap(wrap)
    radius = _check_radius(radius)
    lat, lon, lat0, lon0 = _scalars(lat=lat, lon=lon, lat0=lat0, lon0=lon0)
    d, bearing = _distance_and_bearing_rad(
        _to_rad(lat0, unit), _to_rad(lon0, unit), _to_rad(lat, unit), _to_rad(lon, unit), radius
    )
    same = _coincident(*(x if unit == "deg" else x / _DEG for x in (lat, lon, lat0, lon0)))
    d, bearing = ca.if_else(same, 0.0, d), ca.if_else(same, 0.0, bearing)  # the bearing of a point on itself is 0
    if unit == "deg":
        bearing = _wrap_0_360(bearing / _DEG)
    if wrap == "signed":
        bearing = _wrap_pm_180(bearing) if unit == "deg" else _wrap_pm_pi(bearing)
    return bearing, d


def destination(
    lat0: CasadiLike,
    lon0: CasadiLike,
    bearing: CasadiLike,
    distance: CasadiLike,
    *,
    model: str = "sphere",
    radius: float = EARTH_RADIUS_M,
    unit: str = "deg",
) -> tuple[Casadi, Casadi]:
    """Destination from a reference, an initial bearing and a distance.

    Parameters
    ----------
    lat0, lon0 : SX, MX, DM or float
        The reference, in ``unit``.
    bearing : SX, MX, DM or float
        Initial bearing, clockwise from north, in ``unit``.
    distance : SX, MX, DM or float
        Distance [m].
    model : {"sphere"}, optional
        ``"wgs84"`` raises ``ValueError`` (the sphere model only).
    radius : float, optional
        Sphere radius [m].
    unit : {"deg", "rad"}, optional
        Unit of the angles in and out.

    Returns
    -------
    lat, lon : SX, MX or DM
        Destination in ``unit``; the longitude is in ``[-180, 180)`` degrees
        or the same range in radians.

    Raises
    ------
    ValueError
        If ``model`` or ``unit`` is invalid, or ``model="wgs84"``.
        Also if an argument is not a scalar or ``radius`` is not positive.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.geodesic.destination`; sphere model only.
    Snyder (1987), eqs. 5-5 and 5-6, p. 31.

    References
    ----------
    .. [1] Snyder (1987), eqs. 5-5 and 5-6, p. 31.
    """
    _check_sphere(model, unit)
    radius = _check_radius(radius)
    lat0, lon0, bearing, distance = (
        _scalar(lat0, "lat0"), _scalar(lon0, "lon0"), _scalar(bearing, "bearing"), _scalar(distance, "distance")
    )
    lat_deg, lon_deg = _destination_deg(
        lat0 if unit == "deg" else lat0 / _DEG,
        lon0 if unit == "deg" else lon0 / _DEG,
        _to_rad(bearing, unit),
        distance,
        radius,
    )
    if unit == "rad":
        return lat_deg * _DEG, lon_deg * _DEG
    return lat_deg, lon_deg


def dms_to_decimal(degrees: CasadiLike, minutes: CasadiLike, seconds: CasadiLike = 0.0) -> Casadi:
    """Degrees, minutes and seconds to decimal degrees.

    The sign of ``degrees`` is the sign of the result (``-0.0`` counts as negative).

    Parameters
    ----------
    degrees, minutes : SX, MX, DM or float
    seconds : SX, MX, DM or float, optional

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.geodesic.dms_to_decimal`.
    """
    degrees, minutes, seconds = _scalars(degrees=degrees, minutes=minutes, seconds=seconds)
    sign = ca.copysign(1.0, degrees)
    return sign * (ca.fabs(degrees) + minutes / 60.0 + seconds / 3600.0)


class Geodesic:
    """Namespace of the functions of `more_transformations.casadi.geodesic`."""

    bearing_and_range = staticmethod(bearing_and_range)
    destination = staticmethod(destination)
    dms_to_decimal = staticmethod(dms_to_decimal)
