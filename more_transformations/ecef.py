"""Exact WGS-84 geodesy: geodetic, ECEF and local NED/ENU coordinates.

Geodetic coordinates are ``(lat, lon, h)``: latitude and longitude in degrees
(radians with ``unit="rad"``) and the height above the WGS-84 ellipsoid in
metres. Local frames are anchored at a reference ``(lat0, lon0, h0)``; a point
comes first and its reference after it. Every angle a function takes or
returns, bearings included, is in ``unit``.

Equations:

* ``N = a / sqrt(1 - e^2 sin^2 mu)`` (Fossen 2011, eq. 2.88, p. 36; Farrell
  2008, eq. 2.7, p. 32); geodetic to ECEF ``x = (N + h) cos mu cos l``,
  ``y = (N + h) cos mu sin l``, ``z = (N (1 - e^2) + h) sin mu`` (Fossen 2011,
  eq. 2.93, p. 38; Farrell 2008, eqs. 2.9-2.11, p. 33).
* ECEF to geodetic: Fossen (2011), Algorithm 2.4 and eqs. 2.89-2.92, p. 37;
  Farrell (2008), p. 34; see `ecef_to_llh`.
* ``R_en = [[-cl smu, -sl, -cl cmu], [-sl smu, cl, -sl cmu], [cmu, 0, -smu]]``
  NED to ECEF (Fossen 2011, eq. 2.84, p. 34); ``p_ned = R_en^T (p_ecef -
  p_ecef,ref)`` (eqs. 2.82-2.84, p. 34).
* Normal gravity ``g = g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu)``
  (Farrell 2008, eq. 2.8, p. 33); the Earth rotation rate in NED
  ``w_ie^n = w_e [cos mu, 0, -sin mu]`` (Farrell 2008, eq. 12.8, p. 433).
* Radii of curvature ``R_N = N`` and ``R_M = R_N (1 - e^2) / (1 - e^2 sin^2
  mu)`` (Farrell 2008, eqs. 2.6-2.7, p. 32).
* Bearing ``atan2(e, n)``, clockwise from north (Fossen 2011, Definition 2.4,
  p. 39), range ``sqrt(n^2 + e^2)``.
* Geocentric latitude ``atan2(z, sqrt(x^2 + y^2))`` of the ECEF point of
  ``(mu, h)``, i.e. ``atan2((N (1 - e^2) + h) sin mu, (N + h) cos mu)``
  (Farrell 2008, eqs. 2.9-2.11, p. 33).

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

from typing import Any, overload

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import frames as _frames
from more_transformations._shapes import (
    as_float as _as_float,
    check_wrap as _check_wrap,
    map_scalars,
    mat_vec,
    real_scalar as _real_scalar,
    tolerance,
)
from more_transformations._units import check_unit, from_rad as _from_rad, to_rad as _to_rad
from more_transformations.constants import GRAVITY_EQUATOR, GRAVITY_K, HEIGHT_MIN, WGS84_A, WGS84_B, WGS84_E2
from more_transformations.kernels.angles import wrap_0_2pi, wrap_0_360
from more_transformations.kernels.ecef import earth_rate_ned as _earth_rate_ned_kernel
from more_transformations.kernels.ecef import meridian_radius as _meridian_radius
from more_transformations.kernels.ecef import prime_vertical_radius as _prime_vertical_radius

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

def _xyz(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> NDArray[np.float64]:
    """Three components as one array with the components on the last axis."""
    return np.stack(np.broadcast_arrays(*(_as_float(v) for v in (a, b, c))), axis=-1)


def _one_or_many(a: Any) -> Any:
    """A float for a scalar, the array otherwise."""
    return float(a) if np.ndim(a) == 0 else a


_HEIGHT_SLACK = 1e-3  # [m] allowance for the rounding of a height computed at HEIGHT_MIN
_KMAX = 20  # iteration cap of ecef_to_llh


def llh_to_ecef(lat: ArrayLike, lon: ArrayLike, h: ArrayLike, *, unit: str = "deg") -> NDArray[np.float64]:
    """Geodetic coordinates to Earth-centred Earth-fixed (ECEF) coordinates.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        Geodetic latitude and longitude, in ``unit``.
    h : float or array_like, shape (N,)
        Height above the WGS-84 ellipsoid [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat`` and ``lon``.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``[x, y, z]`` [m]; one row per point.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.93, p. 38; Farrell (2008), eqs. 2.9-2.11, p. 33.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ecef.llh_to_ecef(0.0, 90.0, 100.0).round(3).tolist()
    [0.0, 6378237.0, 0.0]
    """
    lat = _to_rad(lat, unit)
    lon = _to_rad(lon, unit)
    h = _as_float(h)
    N = _prime_vertical_radius(lat)  # (Fossen 2011, eq. 2.88, p. 36; Farrell 2008, eq. 2.7, p. 32)
    x = (N + h) * np.cos(lat) * np.cos(lon)  # (Fossen 2011, eq. 2.93, p. 38; Farrell 2008, eq. 2.9, p. 33)
    y = (N + h) * np.cos(lat) * np.sin(lon)  # (Farrell 2008, eq. 2.10, p. 33)
    z = (N * (1 - WGS84_E2) + h) * np.sin(lat)  # (Farrell 2008, eq. 2.11, p. 33)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


_COORD_MAX = 1e100  # [m], see the overflow guard in `_ecef_to_llh_one`


def _ecef_to_llh_one(x: float, y: float, z: float, tol: float, unit: str) -> tuple[float, float, float]:
    """`ecef_to_llh` for one point."""
    a = WGS84_A
    e2 = WGS84_E2

    # Overflow guard. The iteration squares x and y and multiplies p by cos and sin; with every coordinate at most
    # _COORD_MAX = 1e100 m the squares stay below 1e200, far under the binary64 maximum 1.8e308 (x**2 alone overflows
    # at 1.3e154 m). The bound is 1e91 times the supported height of 1e9 m.
    if not (abs(x) <= _COORD_MAX and abs(y) <= _COORD_MAX and abs(z) <= _COORD_MAX):
        raise ValueError(
            f"ecef_to_llh: the point (x, y, z) = ({x}, {y}, {z}) m is outside the supported domain "
            f"(each coordinate at most {_COORD_MAX:g} m in magnitude)"
        )

    p = np.sqrt(x**2 + y**2)  # (Fossen 2011, Algorithm 2.4, step 1, p. 37)
    lon = np.arctan2(y, x)  # (Fossen 2011, eq. 2.89, p. 37)

    # Earth centre: lat = 0, lon = 0, h = -a is one preimage, llh_to_ecef(0, 0, -a) = (0, 0, 0)
    if p == 0.0 and z == 0.0:
        return _from_rad(0.0, unit), _from_rad(0.0, unit), -a

    # start tan mu0 = z / (p (1 - e^2)) (Algorithm 2.4, step 2); on the polar axis the loop below
    # is finite and gives h = |z| - b, so no separate branch is needed
    lat = np.arctan2(z, p * (1 - e2))
    diff = np.inf
    k = 0

    while diff > tol and k < _KMAX:  # stop test (Algorithm 2.4, step 6, p. 37)
        k += 1
        N = _prime_vertical_radius(lat)  # (Fossen 2011, eq. 2.88, p. 36)
        # polar-stable height (Notes), a^2 / N = a sqrt(1 - e^2 sin^2 mu); differs from eq. 2.91
        h = p * np.cos(lat) + z * np.sin(lat) - a**2 / N
        lat_next = np.arctan2(z, p * (1 - e2 * (N / (N + h))))  # (Fossen 2011, eq. 2.90, p. 37)
        diff = abs(lat_next - lat)
        lat = lat_next

    if not diff <= tol:
        raise ValueError(
            f"ecef_to_llh did not converge in {_KMAX} updates (last latitude step {diff:.3g} rad); "
            f"the point (x, y, z) = ({x}, {y}, {z}) m is outside the supported height domain"
        )

    N = _prime_vertical_radius(lat)
    h = p * np.cos(lat) + z * np.sin(lat) - a**2 / N  # polar-stable height (Notes)
    if not (abs(lat) <= np.pi / 2 and h >= HEIGHT_MIN - _HEIGHT_SLACK):
        raise ValueError(
            f"ecef_to_llh: the point (x, y, z) = ({x}, {y}, {z}) m has height {h:.6g} m below the "
            f"supported domain h >= {HEIGHT_MIN:g} m"
        )

    return _from_rad(lat, unit), _from_rad(lon, unit), h

def ecef_to_llh(x: ArrayLike, y: ArrayLike, z: ArrayLike, *, tol: float = 1e-12, unit: str = "deg") -> tuple[Any, Any, Any]:
    """ECEF coordinates to geodetic latitude, longitude and height.

    Parameters
    ----------
    x, y, z : float or array_like, shape (N,)
        ECEF coordinates [m].
    tol : float, optional
        Stop when a latitude step is at most ``tol`` [rad], finite and >= 0; it must exceed the
        binary64 resolution of the latitude (about 1e-15), so ``tol=0`` asks for a step of
        exactly 0 and raises the non-convergence `ValueError` if 20 updates do not reach it.
    unit : {"deg", "rad"}, optional
        Unit of the returned latitude and longitude.

    Returns
    -------
    lat, lon, h : float or numpy.ndarray, shape (N,)
        Geodetic latitude and longitude, in ``unit``, and the height above the
        ellipsoid [m].

    Raises
    ------
    ValueError
        If ``unit`` is invalid, the iteration does not converge in 20 updates,
        the point is below the supported height domain
        (``h < -1e5`` m, with a 1 mm allowance for rounding), or a coordinate
        is NaN or larger than 1e100 m in magnitude (the squares of the iteration would overflow).

    Notes
    -----
    Algorithm: ``l = atan2(y, x)``, ``p = sqrt(x^2 + y^2)``, start
    ``tan mu0 = z / (p (1 - e^2))``, iterate ``tan mu = z / (p (1 - e^2 N /
    (N + h)))``. The height is computed as
    ``h = p cos mu + z sin mu - a sqrt(1 - e^2 sin^2 mu)`` instead of
    ``p / cos mu - N``, which divides by ``cos mu`` on the polar axis. The two
    are equal: from ``p = (N + h) cos mu`` and ``z = (N (1 - e^2) + h) sin mu``
    (Farrell 2008, eqs. 2.9-2.11, p. 33), ``p cos mu + z sin mu = N (1 - e^2
    sin^2 mu) + h = a sqrt(1 - e^2 sin^2 mu) + h``. The form is also stationary
    in ``mu`` at the solution, so the height error is second order in the
    latitude error.

    Supported domain: ``-1e5 m <= h <= 1e9 m``. With ``G(mu) = atan2(z, p (1 -
    e^2 N / (N + H)))`` and ``H(mu)`` the height form above, on this domain:
    the start satisfies ``|mu0 - mu*| < 0.0034`` rad; for ``|mu - mu*| <=
    0.0034`` rad, ``|G'(mu)| < 1e-4``, so ``G`` contracts there; after ``k``
    updates the error is below ``0.0034 * 1e-4^k`` rad. Four updates give
    3.4e-19 rad, below the binary64 spacing of any latitude of order one. This
    bounds the error of the iteration, not the rounding of the result: the
    forward residual is below 5e-7 m for heights from -1e5 m to 1e9 m. Above
    1e9 m the result is returned without the guarantee.

    Earth centre ``(0, 0, 0)``: the preimage is not unique; ``lat = 0``,
    ``lon = 0``, ``h = -a`` is returned. Polar axis (``p = 0``, ``z != 0``):
    latitude ``sign(z) 90 deg``, longitude 0 (indeterminate), ``h = |z| - b``.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.4 and eqs. 2.89-2.92, p. 37; Farrell (2008), p. 34.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> x, y, z = ecef.llh_to_ecef(63.4, 10.4, 20.0)
    >>> tuple(round(float(v), 6) for v in ecef.ecef_to_llh(x, y, z))
    (63.4, 10.4, 20.0)
    """
    check_unit(unit)
    tol = tolerance(tol, "tol")
    return map_scalars(lambda a, b, c: _ecef_to_llh_one(a, b, c, tol, unit), x, y, z, n_out=3)


def R_ecef_ned(lat0: ArrayLike, lon0: ArrayLike, *, unit: str = "deg") -> NDArray[np.float64]:
    """Rotation matrix ECEF to NED at a reference latitude and longitude.

    The rows are the north, east and down unit vectors expressed in ECEF.

    Parameters
    ----------
    lat0, lon0 : float or array_like, shape (N,)
        Reference latitude and longitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat0`` and ``lon0``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``R_en^T``, with ``p_ned = R p_ecef``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84, p. 34 (transposed).

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ecef.R_ecef_ned(0.0, 0.0).round(3) + 0.0
    array([[ 0.,  0.,  1.],
           [ 0.,  1.,  0.],
           [-1.,  0.,  0.]])
    """
    mu = _to_rad(lat0, unit)
    lam = _to_rad(lon0, unit)

    mu, lam = np.broadcast_arrays(_as_float(mu), _as_float(lam))
    cl, sl = np.cos(lam), np.sin(lam)
    cmu, smu = np.cos(mu), np.sin(mu)

    R = np.zeros(cl.shape + (3, 3))  # R_en^T (Fossen 2011, eq. 2.84, p. 34)
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = -cl * smu, -sl * smu, cmu
    R[..., 1, 0], R[..., 1, 1] = -sl, cl
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = -cl * cmu, -sl * cmu, -smu
    return R


def R_ned_ecef(lat0: ArrayLike, lon0: ArrayLike, *, unit: str = "deg") -> NDArray[np.float64]:
    """Rotation matrix NED to ECEF at a reference latitude and longitude.

    Parameters
    ----------
    lat0, lon0 : float or array_like, shape (N,)
        Reference latitude and longitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat0`` and ``lon0``.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        ``R_en`` with ``p_ecef = R p_ned``; the transpose of `R_ecef_ned`.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84, p. 34.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import ecef
    >>> bool(np.allclose(ecef.R_ned_ecef(63.4, 10.4) @ ecef.R_ecef_ned(63.4, 10.4), np.eye(3)))
    True
    """
    return np.swapaxes(R_ecef_ned(lat0, lon0, unit=unit), -1, -2)


def ecef_to_ned(
    x: ArrayLike, y: ArrayLike, z: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """ECEF coordinates to local NED relative to a reference.

    ``p_ned = R_en^T (p_ecef - p_ref)``.

    Parameters
    ----------
    x, y, z : float or array_like, shape (N,)
        ECEF coordinates [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        Reference (origin of the NED frame): latitude and longitude in
        ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat0`` and ``lon0``.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``[n, e, d]`` [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.82-2.84, p. 34.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ref = (63.4, 10.4, 20.0)
    >>> ecef.ecef_to_ned(*ecef.ned_to_ecef(100.0, -50.0, 5.0, *ref), *ref).round(6)
    array([100., -50.,   5.])
    """
    ref_ecef = llh_to_ecef(lat0, lon0, h0, unit=unit)
    d_ecef = _xyz(x, y, z) - ref_ecef  # position relative to the origin, in ECEF axes
    R = R_ecef_ned(lat0, lon0, unit=unit)
    return mat_vec(R, d_ecef)  # (Fossen 2011, eq. 2.84, p. 34)


def ned_to_ecef(
    n: ArrayLike, e: ArrayLike, d: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """Local NED coordinates relative to a reference to ECEF.

    ``p_ecef = p_ref + R_en p_ned``.

    Parameters
    ----------
    n, e, d : float or array_like, shape (N,)
        North, east and down offset from the reference [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        Reference (origin of the NED frame): latitude and longitude in
        ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat0`` and ``lon0``.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``[x, y, z]`` [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.82-2.84, p. 34.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ecef.ned_to_ecef(0.0, 0.0, 0.0, 0.0, 0.0, 0.0).round(3) + 0.0
    array([6378137.,       0.,       0.])
    """
    ref_ecef = llh_to_ecef(lat0, lon0, h0, unit=unit)
    R = R_ecef_ned(lat0, lon0, unit=unit)
    return ref_ecef + mat_vec(np.swapaxes(R, -1, -2), _xyz(n, e, d))  # (Fossen 2011, eq. 2.84, p. 34)


def llh_to_ned(
    lat: ArrayLike, lon: ArrayLike, h: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """NED displacement of a geodetic point relative to a reference.

    The ECEF difference of the two points rotated into NED at the reference.

    Parameters
    ----------
    lat, lon, h : float or array_like, shape (N,)
        The point: latitude and longitude in ``unit``, height [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``[n, e, d]`` of the point in the local tangent frame of the
        reference [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.84, 2.93, pp. 34, 38.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> n, e, d = ecef.llh_to_ned(63.001, 10.0, 0.0, 63.0, 10.0, 0.0)
    >>> round(float(n)), round(float(e))
    (111, 0)
    """
    xyz = llh_to_ecef(lat, lon, h, unit=unit)
    return ecef_to_ned(xyz[..., 0], xyz[..., 1], xyz[..., 2], lat0, lon0, h0, unit=unit)  # (Fossen 2011, eqs. 2.84, 2.93)


def ned_to_llh(
    n: ArrayLike,
    e: ArrayLike,
    d: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike,
    *,
    tol: float = 1e-12,
    unit: str = "deg",
) -> tuple[Any, Any, Any]:
    """Geodetic coordinates of the point at a NED offset from a reference.

    Inverse of `llh_to_ned`: ``p_ecef = p_ref + R_en p_ned``, then
    `ecef_to_llh`.

    Parameters
    ----------
    n, e, d : float or array_like, shape (N,)
        North, east and down offset in the tangent frame of the reference [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    tol : float, optional
        Stop tolerance of `ecef_to_llh` [rad], finite and >= 0.
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes, given and returned.

    Returns
    -------
    lat, lon, h : float or numpy.ndarray, shape (N,)
        Geodetic coordinates of the point, in ``unit`` and metres.

    Raises
    ------
    ValueError
        If ``unit`` is invalid or the point is outside the domain of
        `ecef_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.84 and Algorithm 2.4, pp. 34, 37.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> lat, lon, h = ecef.ned_to_llh(1000.0, 0.0, 0.0, 63.0, 10.0, 0.0)
    >>> round(float(lat), 4), round(float(lon), 4)
    (63.009, 10.0)
    """
    xyz = ned_to_ecef(n, e, d, lat0, lon0, h0, unit=unit)
    return ecef_to_llh(xyz[..., 0], xyz[..., 1], xyz[..., 2], tol=tol, unit=unit)  # (Fossen 2011, Algorithm 2.4)


def llh_to_enu(
    lat: ArrayLike, lon: ArrayLike, h: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """ENU displacement of a geodetic point relative to a reference.

    `llh_to_ned` followed by the NED-to-ENU axis swap.

    Parameters
    ----------
    lat, lon, h : float or array_like, shape (N,)
        The point: latitude and longitude in ``unit``, height [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        ``[e, n, u]`` [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), p. 17.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> e, n, u = ecef.llh_to_enu(63.0, 10.001, 0.0, 63.0, 10.0, 0.0)
    >>> round(float(e)), round(float(n))
    (51, 0)
    """
    return _frames.ned_to_enu(llh_to_ned(lat, lon, h, lat0, lon0, h0, unit=unit))


def enu_to_llh(
    e: ArrayLike,
    n: ArrayLike,
    u: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    h0: ArrayLike,
    *,
    tol: float = 1e-12,
    unit: str = "deg",
) -> tuple[Any, Any, Any]:
    """Geodetic coordinates of the point at an ENU offset from a reference.

    Inverse of `llh_to_enu`.

    Parameters
    ----------
    e, n, u : float or array_like, shape (N,)
        East, north and up offset in the tangent frame of the reference [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    tol : float, optional
        Stop tolerance of `ecef_to_llh` [rad], finite and >= 0.
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes, given and returned.

    Returns
    -------
    lat, lon, h : float or numpy.ndarray, shape (N,)
        Geodetic coordinates of the point, in ``unit`` and metres.

    Raises
    ------
    ValueError
        If ``unit`` is invalid or the point is outside the domain of
        `ecef_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), p. 17.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ref = (63.43, 10.40, 5.0)
    >>> enu = ecef.llh_to_enu(63.431, 10.402, 2.0, *ref)
    >>> tuple(round(float(v), 6) for v in ecef.enu_to_llh(*enu, *ref))
    (63.431, 10.402, 2.0)
    """
    ned = _frames.enu_to_ned(_xyz(e, n, u))
    return ned_to_llh(ned[..., 0], ned[..., 1], ned[..., 2], lat0, lon0, h0, tol=tol, unit=unit)


def _ne_bearing_and_range_rad(
    lat: ArrayLike, lon: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, unit: str
) -> tuple[Any, Any]:
    """Bearing [rad] and range [m] in the NED plane at the reference; heights are 0."""
    ned = llh_to_ned(lat, lon, 0.0, lat0, lon0, 0.0, unit=unit)
    n, e = ned[..., 0], ned[..., 1]
    return _one_or_many(np.arctan2(e, n)), _one_or_many(np.hypot(n, e))  # (Fossen 2011, Definition 2.4, p. 39)


def bearing_and_range(
    lat: ArrayLike, lon: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, *, unit: str = "deg", wrap: str = "signed"
) -> tuple[Any, Any]:
    """Bearing and range of a point seen from a reference, in the local NED plane.

    Computed in the tangent plane at the reference with both heights taken as
    0. This is the NED-projected bearing and range, not the great-circle
    bearing and geodesic distance of `more_transformations.geodesic`; the two
    agree closely at short range and diverge over long distances.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        The point, in ``unit``.
    lat0, lon0 : float or array_like, shape (N,)
        The reference, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes and of the returned bearing.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in (-180, 180] degrees or (-pi, pi] radians,
        ``"positive"`` in [0, 360) or [0, 2 pi).

    Returns
    -------
    bearing, range : float or numpy.ndarray, shape (N,)
        Bearing from the reference to the point, clockwise from north, in
        (-180, 180] degrees or (-pi, pi] radians (``wrap="signed"``) or
        [0, 360) degrees or [0, 2 pi) radians; horizontal range [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``, or ``wrap`` is neither ``"signed"`` nor ``"positive"``.

    References
    ----------
    .. [1] Fossen (2011), Definition 2.4, p. 39.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> bearing, rng = ecef.bearing_and_range(63.0, 10.01, 63.0, 10.0)
    >>> round(bearing, 3), round(rng)
    (89.996, 507)
    """
    _check_wrap(wrap)
    bearing, rng = _ne_bearing_and_range_rad(lat, lon, lat0, lon0, unit)
    bearing = _from_rad(bearing, unit)
    if wrap == "positive":
        bearing = wrap_0_360(bearing) if unit == "deg" else wrap_0_2pi(bearing)
    return _one_or_many(bearing), rng


def geocentric_latitude(lat: ArrayLike, h: ArrayLike = 0.0, *, unit: str = "deg") -> Any:
    """Geocentric latitude of a point of given geodetic latitude and height.

    The angle between the equatorial plane and the line from the Earth's centre to the point.

    Parameters
    ----------
    lat : float or array_like, shape (N,)
        Geodetic latitude, in ``unit``.
    h : float or array_like, shape (N,), optional
        Height above the WGS-84 ellipsoid [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat`` and of the result.

    Returns
    -------
    float or numpy.ndarray, shape (N,)
        The geocentric latitude, in ``unit``, in [-90, 90] degrees.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
    TypeError
        If an argument is not a number.

    Notes
    -----
    The ECEF point of ``(mu, h)`` has the distance from the polar axis ``(N + h) cos mu`` and the
    height above the equatorial plane ``(N (1 - e^2) + h) sin mu`` (Farrell 2008, eqs. 2.9-2.11,
    p. 33), so the geocentric latitude is the ``atan2`` of the second over the first. It is 0 at the
    equator and at the poles equal to the geodetic latitude.

    References
    ----------
    .. [1] Farrell (2008), eqs. 2.7 and 2.9-2.11, pp. 32-33.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> round(float(ecef.geocentric_latitude(45.0)), 4)
    44.8076
    """
    mu = _to_rad(lat, unit)
    h = _as_float(h)
    N = _prime_vertical_radius(mu)  # (Farrell 2008, eq. 2.7, p. 32)
    psi = np.arctan2((N * (1 - WGS84_E2) + h) * np.sin(mu), (N + h) * np.cos(mu))  # z / sqrt(x^2 + y^2), (eqs. 2.9-2.11)
    return _one_or_many(_from_rad(psi, unit))


@overload
def gravity(lat: float, *, unit: str = "deg") -> float: ...


@overload
def gravity(lat: Sequence[float], *, unit: str = "deg") -> NDArray[np.float64]: ...


@overload
def gravity(lat: ArrayLike, *, unit: str = "deg") -> float | NDArray[np.float64]: ...


def gravity(lat: ArrayLike, *, unit: str = "deg") -> float | NDArray[np.float64]:
    """Normal gravity at the ellipsoid surface at a latitude.

    ``g = g_e (1 + k sin^2 mu) / sqrt(1 - e^2 sin^2 mu)`` with ``e^2`` the
    WGS-84 value and ``g_e``, ``k`` of `more_transformations.constants`.

    Parameters
    ----------
    lat : float or array_like, shape (N,)
        Geodetic latitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat``.

    Returns
    -------
    float or numpy.ndarray
        Gravitational acceleration [m/s^2].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Farrell (2008), eq. 2.8, p. 33.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> round(float(ecef.gravity(0.0)), 4), round(float(ecef.gravity(90.0)), 4)
    (9.7803, 9.8322)
    """
    mu = _to_rad(lat, unit)
    sin_mu = np.sin(mu)
    return GRAVITY_EQUATOR * (1 + GRAVITY_K * sin_mu**2) / np.sqrt(1 - WGS84_E2 * sin_mu**2)  # (Farrell 2008, eq. 2.8, p. 33)


def earth_rate_ned(lat: ArrayLike, *, unit: str = "deg") -> NDArray[np.float64]:
    """Earth rotation rate relative to inertial space, in the local NED axes.

    ``w_ie^n = w_e [cos(mu), 0, -sin(mu)]``; the transport rate of a moving
    frame is not included.

    Parameters
    ----------
    lat : float or array_like, shape (N,)
        Geodetic latitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat``.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        North, east and down components [rad/s]; the east component is 0.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Farrell (2008), eq. 12.8, p. 433.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> ecef.earth_rate_ned(0.0) + 0.0
    array([7.292115e-05, 0.000000e+00, 0.000000e+00])
    """
    mu = _to_rad(lat, unit)
    return np.stack(np.broadcast_arrays(*_earth_rate_ned_kernel(_as_float(mu))), axis=-1)  # (Farrell 2008, eq. 12.8, p. 433)


@overload
def radii_of_curvature(lat: float, *, unit: str = "deg") -> tuple[float, float]: ...


@overload
def radii_of_curvature(lat: ArrayLike, *, unit: str = "deg") -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]: ...


def radii_of_curvature(lat: ArrayLike, *, unit: str = "deg") -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Prime-vertical and meridian radii of curvature of the WGS-84 ellipsoid.

    Parameters
    ----------
    lat : float or array_like, shape (N,)
        Geodetic latitude, in ``unit``.
    unit : {"deg", "rad"}, optional
        Unit of ``lat``.

    Returns
    -------
    R_N, R_M : float or numpy.ndarray, shape (N,)
        Prime-vertical radius ``a / sqrt(1 - e^2 sin^2 mu)`` and meridian
        radius ``R_N (1 - e^2) / (1 - e^2 sin^2 mu)`` [m], in this order.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Farrell (2008), eqs. 2.6-2.7, p. 32.

    Examples
    --------
    >>> from more_transformations import ecef
    >>> R_N, R_M = ecef.radii_of_curvature(0.0)
    >>> round(float(R_N), 1), round(float(R_M), 1)
    (6378137.0, 6335439.3)
    """
    mu = _to_rad(lat, unit)
    Rn = _prime_vertical_radius(mu)  # (Farrell 2008, eq. 2.7, p. 32)
    Rm = _meridian_radius(mu)  # (Farrell 2008, eq. 2.6, p. 32)
    return Rn, Rm


class ECEF:
    """Namespace of the functions of `more_transformations.ecef`."""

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
