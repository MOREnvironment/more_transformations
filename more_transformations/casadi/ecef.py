"""CasADi form of `more_transformations.ecef`: exact WGS-84 geodesy.

Same names and signatures as the NumPy module (angles in degrees by default,
heights in metres; ``unit="rad"`` for radians), for one point at a time,
except that ``ecef_to_llh`` runs a fixed number of latitude iterations
(``iterations``) instead of looping until the change is below ``tol``. See the
NumPy module for the equations, the domain and the references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.3, eqs. 2.82-2.93, Algorithm 2.4 and
   Table 2.2, pp. 34-38; Definition 2.4, p. 39.
.. [2] Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
   McGraw-Hill, New York. Section 2.3, Table 2.1 and eqs. 2.3-2.11, pp. 31-34;
   eq. 12.8, p. 433.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.utils import (
    _check_wrap,
    _from_rad,
    _positive_integer,
    _scalar,
    _to_rad,
    _wrap_0_2pi,
    _wrap_0_360,
)
from more_transformations.constants import (
    GRAVITY_EQUATOR,
    GRAVITY_K,
    WGS84_A,
    WGS84_E2,
    WGS84_OMEGA_E,
)

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = [
    "llh_to_ecef",
    "ecef_to_llh",
    "R_ned_ecef",
    "R_ecef_ned",
    "ecef_to_ned",
    "ned_to_ecef",
    "llh_to_ned",
    "ned_to_llh",
    "llh_to_enu",
    "enu_to_llh",
    "bearing_and_range",
    "geocentric_latitude",
    "gravity",
    "earth_rate_ned",
    "radii_of_curvature",
]

_NED_TO_LLH_ITERATIONS = 10


def _prime_vertical_radius(mu: CasadiLike) -> Casadi:
    """``N(mu) = a / sqrt(1 - e^2 sin^2 mu)`` for the latitude ``mu`` [rad] (Fossen 2011, eq. 2.88, p. 36)."""
    return WGS84_A / ca.sqrt(1 - WGS84_E2 * ca.sin(mu) ** 2)  # (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32)


def _radii_rad(mu: CasadiLike) -> tuple[Casadi, Casadi]:
    """(R_N, R_M) at the latitude ``mu`` [rad] (Farrell 2008, eqs. 2.6-2.7, p. 32)."""
    Rn = _prime_vertical_radius(mu)  # (Farrell 2008, eq. 2.7, p. 32)
    Rm = Rn * ((1 - WGS84_E2) / (1 - WGS84_E2 * ca.sin(mu) ** 2))  # (Farrell 2008, eq. 2.6, p. 32)
    return Rn, Rm


def llh_to_ecef(lat: CasadiLike, lon: CasadiLike, h: CasadiLike, *, unit: str = "deg") -> Casadi:
    """Geodetic coordinates to ECEF.

    Parameters
    ----------
    lat, lon : SX, MX, DM or float
        Latitude and longitude in ``unit``.
    h : SX, MX, DM or float
        Ellipsoidal height [m].
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        ``[x, y, z]`` [m], a column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.llh_to_ecef`; no batch form. Fossen
    (2011), eq. 2.93, p. 38.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.93, p. 38; Farrell (2008), eqs. 2.9-2.11, p. 33.

    Examples
    --------
    >>> from more_transformations.casadi import ecef
    >>> [round(float(x)) for x in ecef.llh_to_ecef(0.0, 0.0, 0.0).nz]
    [6378137, 0, 0]
    """
    lat, lon, h = _scalar(lat, "lat"), _scalar(lon, "lon"), _scalar(h, "h")
    mu, lam = _to_rad(lat, unit), _to_rad(lon, unit)
    N = _prime_vertical_radius(mu)
    return ca.vertcat(  # (Fossen 2011, eq. 2.93)
        (N + h) * ca.cos(mu) * ca.cos(lam),
        (N + h) * ca.cos(mu) * ca.sin(lam),
        (N * (1 - WGS84_E2) + h) * ca.sin(mu),
    )


def ecef_to_llh(
    x: CasadiLike, y: CasadiLike, z: CasadiLike, *, iterations: int = 4, unit: str = "deg"
) -> tuple[Casadi, Casadi, Casadi]:
    """ECEF coordinates to geodetic coordinates.

    The latitude iteration of Fossen (2011), Algorithm 2.4, runs a fixed number
    of times. On the supported domain (ellipsoidal height from -1e5 m to
    1e9 m) four iterations bound the latitude error by 3.4e-19 rad in exact
    arithmetic. The Earth centre gives ``(0, 0, -a)``.

    Parameters
    ----------
    x, y, z : SX, MX, DM or float
        ECEF position [m].
    iterations : int, optional
        Number of latitude updates.
    unit : {"deg", "rad"}, optional
        Unit of the returned latitude and longitude.

    Returns
    -------
    lat, lon, h : SX, MX or DM
        Latitude and longitude in ``unit``, height [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.ecef_to_llh`. Differences: ``iterations``
    replaces ``tol``; there is no error outside the domain (the result is then
    not guaranteed).

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.4 and eqs. 2.89-2.92, p. 37; Farrell (2008), p. 34.
    """
    iterations = _positive_integer(iterations, "iterations")
    x, y, z = _scalar(x, "x"), _scalar(y, "y"), _scalar(z, "z")
    p_axis = ca.sqrt(x**2 + y**2)  # (Fossen 2011, Algorithm 2.4, step 1, p. 37)
    centre = (p_axis == 0) * (z == 0)  # the Earth centre, the one point where N + h = 0
    p = p_axis + centre  # 1.0 at the centre: keeps the unused iteration finite
    lon = ca.atan2(y, x)  # (eq. 2.89)
    lat = ca.atan2(z, p * (1 - WGS84_E2))  # (Algorithm 2.4, step 2)
    for _ in range(iterations):
        N = _prime_vertical_radius(lat)
        h = p * ca.cos(lat) + z * ca.sin(lat) - WGS84_A**2 / N  # polar-stable height
        lat = ca.atan2(z, p * (1 - WGS84_E2 * (N / (N + h))))  # (eq. 2.90)
    N = _prime_vertical_radius(lat)
    h = p * ca.cos(lat) + z * ca.sin(lat) - WGS84_A**2 / N
    lat = (1 - centre) * lat  # centre convention lat = 0, lon = 0, h = -a
    lon = (1 - centre) * lon
    h = (1 - centre) * h - centre * WGS84_A
    return _from_rad(lat, unit), _from_rad(lon, unit), h


def R_ecef_ned(lat0: CasadiLike, lon0: CasadiLike, *, unit: str = "deg") -> Casadi:
    """Rotation from ECEF to the local NED frame.

    Parameters
    ----------
    lat0, lon0 : SX, MX, DM or float
        Latitude and longitude of the NED origin, in ``unit``.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        3x3 matrix; its rows are the north, east and down unit vectors in ECEF.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.R_ecef_ned`. Fossen (2011), eq. 2.84, p. 34.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84, p. 34 (transposed).
    """
    lat0, lon0 = _scalar(lat0, "lat0"), _scalar(lon0, "lon0")
    mu, lam = _to_rad(lat0, unit), _to_rad(lon0, unit)
    cl, sl = ca.cos(lam), ca.sin(lam)
    cmu, smu = ca.cos(mu), ca.sin(mu)
    return ca.vertcat(
        ca.horzcat(-cl * smu, -sl * smu, cmu),
        ca.horzcat(-sl, cl, 0.0),
        ca.horzcat(-cl * cmu, -sl * cmu, -smu),
    )


def R_ned_ecef(lat0: CasadiLike, lon0: CasadiLike, *, unit: str = "deg") -> Casadi:
    """Rotation from the local NED frame to ECEF, the transpose of `R_ecef_ned`.

    Parameters
    ----------
    lat0, lon0 : SX, MX, DM or float
        Latitude and longitude of the NED origin, in ``unit``.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.R_ned_ecef`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84, p. 34.
    """
    return R_ecef_ned(lat0, lon0, unit=unit).T


def ecef_to_ned(
    x: CasadiLike,
    y: CasadiLike,
    z: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    unit: str = "deg",
) -> Casadi:
    """ECEF position to local NED relative to a reference.

    Parameters
    ----------
    x, y, z : SX, MX, DM or float
        ECEF position [m].
    lat0, lon0, h0 : SX, MX, DM or float
        Reference latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        ``[n, e, d]`` [m], a column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.ecef_to_ned`. Fossen (2011), eqs. 2.82-2.84, p. 34.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.82-2.84, p. 34.
    """
    x, y, z = _scalar(x, "x"), _scalar(y, "y"), _scalar(z, "z")
    ref = llh_to_ecef(lat0, lon0, h0, unit=unit)
    return R_ecef_ned(lat0, lon0, unit=unit) @ (ca.vertcat(x, y, z) - ref)


def ned_to_ecef(
    n: CasadiLike,
    e: CasadiLike,
    d: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    unit: str = "deg",
) -> Casadi:
    """Local NED offset from a reference to ECEF position.

    Parameters
    ----------
    n, e, d : SX, MX, DM or float
        Offset [m].
    lat0, lon0, h0 : SX, MX, DM or float
        Reference latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        ``[x, y, z]`` [m], a column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.ned_to_ecef`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.82-2.84, p. 34.
    """
    n, e, d = _scalar(n, "n"), _scalar(e, "e"), _scalar(d, "d")
    ref = llh_to_ecef(lat0, lon0, h0, unit=unit)
    return ref + R_ecef_ned(lat0, lon0, unit=unit).T @ ca.vertcat(n, e, d)


def llh_to_ned(
    lat: CasadiLike,
    lon: CasadiLike,
    h: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    unit: str = "deg",
) -> Casadi:
    """Geodetic point to local NED relative to a reference.

    Parameters
    ----------
    lat, lon, h : SX, MX, DM or float
        The point: latitude and longitude in ``unit``, height [m].
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        ``[n, e, d]`` [m], a column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.llh_to_ned`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.84, 2.93, pp. 34, 38.

    Examples
    --------
    >>> from more_transformations.casadi import ecef
    >>> [round(float(x), 3) for x in ecef.llh_to_ned(63.0, 10.0, 0.0, 63.0, 10.0, 0.0).nz]
    [0.0, 0.0, 0.0]
    """
    p = llh_to_ecef(lat, lon, h, unit=unit)
    return ecef_to_ned(p[0], p[1], p[2], lat0, lon0, h0, unit=unit)  # (Fossen 2011, eqs. 2.84, 2.93)


def _ned_to_llh(
    n: CasadiLike,
    e: CasadiLike,
    d: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    unit: str,
    iterations: int,
) -> Casadi:
    iterations = _positive_integer(iterations, "iterations")
    p = ned_to_ecef(n, e, d, lat0, lon0, h0, unit=unit)
    return ecef_to_llh(p[0], p[1], p[2], iterations=iterations, unit=unit)


def ned_to_llh(
    n: CasadiLike,
    e: CasadiLike,
    d: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    iterations: int = _NED_TO_LLH_ITERATIONS,
    unit: str = "deg",
) -> Casadi:
    """Local NED offset from a reference to a geodetic point.


    Parameters
    ----------
    n, e, d : SX, MX, DM or float
        Offset [m].
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
    iterations : int, optional
        Latitude iterations of `ecef_to_llh` (default 10).
    unit : {"deg", "rad"}, optional

    Returns
    -------
    lat, lon, h : SX, MX or DM
        Latitude and longitude in ``unit``, height [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.ned_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84 and Algorithm 2.4, pp. 34, 37.
    """
    return _ned_to_llh(n, e, d, lat0, lon0, h0, unit, iterations)


def llh_to_enu(
    lat: CasadiLike,
    lon: CasadiLike,
    h: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    unit: str = "deg",
) -> Casadi:
    """Geodetic point to local ENU relative to a reference.

    Parameters
    ----------
    lat, lon, h : SX, MX, DM or float
        The point.
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        ``[e, n, u]`` [m], a column.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.llh_to_enu`.

    References
    ----------
    .. [1] Fossen (2011), p. 17.
    """
    from more_transformations.casadi import frames

    return frames.ned_to_enu(llh_to_ned(lat, lon, h, lat0, lon0, h0, unit=unit))


def enu_to_llh(
    e: CasadiLike,
    n: CasadiLike,
    u: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    iterations: int = _NED_TO_LLH_ITERATIONS,
    unit: str = "deg",
) -> Casadi:
    """Local ENU offset from a reference to a geodetic point.

    Parameters
    ----------
    e, n, u : SX, MX, DM or float
        Offset [m].
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
    iterations : int, optional
        Latitude iterations of `ecef_to_llh` (default 10).
    unit : {"deg", "rad"}, optional

    Returns
    -------
    lat, lon, h : SX, MX or DM
        Latitude and longitude in ``unit``, height [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.enu_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), p. 17.
    """
    e, n, u = _scalar(e, "e"), _scalar(n, "n"), _scalar(u, "u")
    from more_transformations.casadi import frames

    ned = frames.enu_to_ned(ca.vertcat(e, n, u))
    return ned_to_llh(ned[0], ned[1], ned[2], lat0, lon0, h0, iterations=iterations, unit=unit)


def _ne_bearing_and_range_rad(
    lat: CasadiLike, lon: CasadiLike, lat0: CasadiLike, lon0: CasadiLike, unit: str
) -> tuple[Casadi, Casadi]:
    ned = llh_to_ned(lat, lon, 0.0, lat0, lon0, 0.0, unit=unit)
    n, e = ned[0], ned[1]
    return ca.atan2(e, n), ca.sqrt(n**2 + e**2)


def bearing_and_range(
    lat: CasadiLike, lon: CasadiLike, lat0: CasadiLike, lon0: CasadiLike, *, unit: str = "deg", wrap: str = "signed"
) -> tuple[Casadi, Casadi]:
    """Bearing and horizontal range of a point from a reference, in the local NED plane.

    Heights are taken as 0.

    Parameters
    ----------
    lat, lon : SX, MX, DM or float
        The point, in ``unit``.
    lat0, lon0 : SX, MX, DM or float
        The reference, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of the angles, the bearing included.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in ``(-180, 180]`` degrees or ``(-pi, pi]`` radians,
        ``"positive"`` in ``[0, 360)`` or ``[0, 2 pi)``.

    Returns
    -------
    bearing, range : SX, MX or DM
        Bearing at the reference, clockwise from north, in ``unit``
        (``(-180, 180]`` degrees or ``(-pi, pi]`` radians, or ``[0, 360)`` and ``[0, 2 pi)``), and range [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``, or ``wrap`` is neither ``"signed"`` nor ``"positive"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.bearing_and_range`. Fossen (2011),
    Definition 2.4, p. 39.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.
    """
    _check_wrap(wrap)
    bearing, rng = _ne_bearing_and_range_rad(lat, lon, lat0, lon0, unit)
    bearing = _from_rad(bearing, unit)
    if wrap == "positive":
        bearing = _wrap_0_360(bearing) if unit == "deg" else _wrap_0_2pi(bearing)
    return bearing, rng


def geocentric_latitude(lat: CasadiLike, h: CasadiLike = 0.0, *, unit: str = "deg") -> Casadi:
    """Geocentric latitude of a point of given geodetic latitude and height.

    Parameters
    ----------
    lat : SX, MX, DM or float
        Geodetic latitude in ``unit``.
    h : SX, MX, DM or float, optional
        Height above the WGS-84 ellipsoid [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat`` and of the result.

    Returns
    -------
    SX, MX or DM
        The geocentric latitude in ``unit``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.geocentric_latitude`; no batch form.

    References
    ----------
    .. [1] Farrell (2008), eqs. 2.7 and 2.9-2.11, pp. 32-33.
    """
    lat, h = _scalar(lat, "lat"), _scalar(h, "h")
    mu = _to_rad(lat, unit)
    N = _prime_vertical_radius(mu)
    z = (N * (1.0 - WGS84_E2) + h) * ca.sin(mu)  # height above the equatorial plane (Farrell 2008, eq. 2.11)
    return _from_rad(ca.atan2(z, (N + h) * ca.cos(mu)), unit)


def gravity(lat: CasadiLike, *, unit: str = "deg") -> Casadi:
    """WGS-84 normal gravity at the ellipsoid surface.

    ``g = g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu)``.

    Parameters
    ----------
    lat : SX, MX, DM or float
        Latitude in ``unit``.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        Gravity [m/s^2].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    Notes
    -----
    Twin of `more_transformations.ecef.gravity`. Farrell (2008), eq. 2.8, p. 33.

    References
    ----------
    .. [1] Farrell (2008), eq. 2.8, p. 33.
    """
    s2 = ca.sin(_to_rad(lat, unit)) ** 2
    return GRAVITY_EQUATOR * (1 + GRAVITY_K * s2) / ca.sqrt(1 - WGS84_E2 * s2)


def earth_rate_ned(lat: CasadiLike, *, unit: str = "deg") -> Casadi:
    """Earth rotation rate in the local NED axes, ``w_e [cos(mu), 0, -sin(mu)]``.

    Parameters
    ----------
    lat : SX, MX, DM or float
        Latitude in ``unit``.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    SX, MX or DM
        Column of three elements [rad/s].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.ecef.earth_rate_ned`. Farrell (2008), eq. 12.8, p. 433.

    References
    ----------
    .. [1] Farrell (2008), eq. 12.8, p. 433.
    """
    lat = _scalar(lat, "lat")
    mu = _to_rad(lat, unit)
    return WGS84_OMEGA_E * ca.vertcat(ca.cos(mu), 0, -ca.sin(mu))


def radii_of_curvature(lat: CasadiLike, *, unit: str = "deg") -> Casadi:
    """Prime-vertical and meridian radii of curvature of the WGS-84 ellipsoid.

    Parameters
    ----------
    lat : SX, MX, DM or float
        Latitude in ``unit``.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    R_N, R_M : SX, MX or DM
        Prime-vertical and meridian radii [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    Notes
    -----
    Twin of `more_transformations.ecef.radii_of_curvature`. Farrell (2008),
    eqs. 2.6-2.7, p. 32.

    References
    ----------
    .. [1] Farrell (2008), eqs. 2.6-2.7, p. 32.
    """
    return _radii_rad(_to_rad(lat, unit))


class ECEF:
    """Namespace of the functions of `more_transformations.casadi.ecef`."""

    llh_to_ecef = staticmethod(llh_to_ecef)
    ecef_to_llh = staticmethod(ecef_to_llh)
    R_ned_ecef = staticmethod(R_ned_ecef)
    R_ecef_ned = staticmethod(R_ecef_ned)
    ecef_to_ned = staticmethod(ecef_to_ned)
    ned_to_ecef = staticmethod(ned_to_ecef)
    llh_to_ned = staticmethod(llh_to_ned)
    ned_to_llh = staticmethod(ned_to_llh)
    llh_to_enu = staticmethod(llh_to_enu)
    enu_to_llh = staticmethod(enu_to_llh)
    bearing_and_range = staticmethod(bearing_and_range)
    geocentric_latitude = staticmethod(geocentric_latitude)
    gravity = staticmethod(gravity)
    earth_rate_ned = staticmethod(earth_rate_ned)
    radii_of_curvature = staticmethod(radii_of_curvature)
