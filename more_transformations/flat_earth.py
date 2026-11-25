"""Flat-Earth approximation of the geodetic to local NED/ENU map.

The same signatures as `more_transformations.ecef`, so that switching between
the exact and the approximate form is a change of module. Geodetic
coordinates are ``(lat, lon, h)`` in degrees (radians with ``unit="rad"``) and
metres; the map is a local linearisation around the reference
``(lat0, lon0, h0)``, not a global chart.

Equations:

* Radii of curvature ``R_N = a / sqrt(1 - e^2 sin^2 mu0)``, ``R_M = R_N
  (1 - e^2) / (1 - e^2 sin^2 mu0)`` (Farrell 2008, eqs. 2.6-2.7, p. 32).
* Geodetic to flat Earth: ``n = (mu - mu0)(R_M + h0)``, ``e = dl (R_N + h0)
  cos mu0``, ``d = h0 - h``, with ``dl = ssa(l - l0)``, the longitude
  difference wrapped to (-pi, pi] (``(-180, 180]`` in degrees) so that it is the short way across the date
  line; flat Earth to geodetic is the inverse, ``l = ssa(l0 + dl)``. The arc
  lengths on the radii of curvature are the local integral of the NED position
  rates of Farrell (2008), eq. 2.38, p. 45 (north ``(R_M + h) d mu``, east
  ``(R_N + h) cos mu d l``, down ``-dh``). The flat-Earth assumption itself:
  Fossen (2011), eqs. 2.85-2.87, p. 35.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.3.1, eqs. 2.85-2.87, p. 35.
.. [2] Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
   McGraw-Hill, New York. Eqs. 2.6-2.7, p. 32; eq. 2.38, p. 45.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from more_transformations._shapes import as_float as _as_float
from numpy.typing import ArrayLike, NDArray

from more_transformations import ecef as _ecef
from more_transformations import frames as _frames
from more_transformations._units import from_rad as _from_rad, to_rad as _to_rad
from more_transformations.kernels import ssa

__all__ = ["llh_to_ned", "ned_to_llh", "llh_to_enu", "enu_to_llh"]


def ned_to_llh(
    n: ArrayLike, e: ArrayLike, d: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> tuple[Any, Any, Any]:
    """Geodetic coordinates of the point at a flat-Earth NED offset from a reference.

    Parameters
    ----------
    n, e, d : float or array_like, shape (N,)
        North, east and down offset from the reference [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat0``, ``lon0`` and of the returned latitude and longitude.

    Returns
    -------
    lat, lon, h : float or numpy.ndarray, shape (N,)
        Geodetic coordinates, in ``unit`` and metres; ``lon`` is in
        (-180, 180] degrees or (-pi, pi] radians.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.85-2.87, p. 35; Farrell (2008), eq. 2.38, p. 45.

    Examples
    --------
    >>> from more_transformations import flat_earth
    >>> lat, lon, h = flat_earth.ned_to_llh(1000.0, 0.0, 0.0, 63.0, 10.0, 0.0)
    >>> round(float(lat), 4), round(float(lon), 4)
    (63.009, 10.0)
    """
    lon0 = _to_rad(lon0, unit)
    lat0 = _to_rad(lat0, unit)

    Rn, Rm = _ecef.radii_of_curvature(lat0, unit="rad")

    n, e, d, h0 = (_as_float(v) for v in (n, e, d, h0))
    dmu = n / (Rm + h0)
    dl = e / ((Rn + h0) * np.cos(lat0))

    lon = ssa(lon0 + dl)
    lat = lat0 + dmu
    h = h0 - d

    lat, lon = _from_rad(lat, unit), _from_rad(lon, unit)
    if any(np.ndim(v) for v in (lat, lon, h)):  # every element has the common batch shape
        lat, lon, h = (np.array(v) for v in np.broadcast_arrays(lat, lon, h))
    return lat, lon, h


def llh_to_ned(
    lat: ArrayLike, lon: ArrayLike, h: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """Flat-Earth NED offset of a geodetic point relative to a reference.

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
        ``[n, e, d]`` [m]. The longitude difference is taken the short way
        across the date line.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.85-2.87, p. 35; Farrell (2008), eq. 2.38, p. 45.

    Examples
    --------
    >>> from more_transformations import flat_earth
    >>> ned = flat_earth.llh_to_ned(0.0, -179.999, 0.0, 0.0, 179.999, 0.0)
    >>> round(float(ned[1]), 1)
    222.6
    """
    lon = _to_rad(lon, unit)
    lat = _to_rad(lat, unit)
    lon0 = _to_rad(lon0, unit)
    lat0 = _to_rad(lat0, unit)

    Rn, Rm = _ecef.radii_of_curvature(lat0, unit="rad")

    h, h0 = _as_float(h), _as_float(h0)
    dl = ssa(lon - lon0)  # Farrell (2008), eq. 2.38, p. 45, integrated locally with the short-way difference
    dmu = lat - lat0

    xn = dmu * (Rm + h0)
    yn = dl * ((Rn + h0) * np.cos(lat0))
    zn = h0 - h

    return np.stack(np.broadcast_arrays(xn, yn, zn), axis=-1)


def llh_to_enu(
    lat: ArrayLike, lon: ArrayLike, h: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> NDArray[np.float64]:
    """Flat-Earth ENU offset of a geodetic point relative to a reference.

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
    >>> from more_transformations import flat_earth
    >>> enu = flat_earth.llh_to_enu(63.0, 10.001, 0.0, 63.0, 10.0, 0.0)
    >>> round(float(enu[0])), round(float(enu[1]))
    (51, 0)
    """
    return _frames.ned_to_enu(llh_to_ned(lat, lon, h, lat0, lon0, h0, unit=unit))


def enu_to_llh(
    e: ArrayLike, n: ArrayLike, u: ArrayLike, lat0: ArrayLike, lon0: ArrayLike, h0: ArrayLike, *, unit: str = "deg"
) -> tuple[Any, Any, Any]:
    """Geodetic coordinates of the point at a flat-Earth ENU offset from a reference.

    Inverse of `llh_to_enu`.

    Parameters
    ----------
    e, n, u : float or array_like, shape (N,)
        East, north and up offset from the reference [m].
    lat0, lon0, h0 : float or array_like, shape (N,)
        The reference: latitude and longitude in ``unit``, height [m].
    unit : {"deg", "rad"}, optional
        Unit of ``lat0``, ``lon0`` and of the returned latitude and longitude.

    Returns
    -------
    lat, lon, h : float or numpy.ndarray, shape (N,)
        Geodetic coordinates, in ``unit`` and metres.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.

    References
    ----------
    .. [1] Fossen (2011), p. 17.

    Examples
    --------
    >>> from more_transformations import flat_earth
    >>> ref = (63.0, 10.0, 0.0)
    >>> enu = flat_earth.llh_to_enu(63.001, 10.001, 5.0, *ref)
    >>> tuple(round(float(v), 6) for v in flat_earth.enu_to_llh(*enu, *ref))
    (63.001, 10.001, 5.0)
    """
    ned = _frames.enu_to_ned(np.stack(np.broadcast_arrays(*(_as_float(v) for v in (e, n, u))), axis=-1))
    return ned_to_llh(ned[..., 0], ned[..., 1], ned[..., 2], lat0, lon0, h0, unit=unit)


class FlatEarth:
    """Namespace of the functions of `more_transformations.flat_earth`."""

    llh_to_ned = staticmethod(llh_to_ned)
    ned_to_llh = staticmethod(ned_to_llh)
    llh_to_enu = staticmethod(llh_to_enu)
    enu_to_llh = staticmethod(enu_to_llh)
