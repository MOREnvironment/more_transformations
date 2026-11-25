"""CasADi form of `more_transformations.flat_earth`: the flat-Earth approximation.

Same names and signatures as the NumPy module, for one point at a time. See
the NumPy module for the equations and the references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.3.1, eqs. 2.85-2.87, p. 35.
.. [2] Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*.
   McGraw-Hill, New York. Eqs. 2.6-2.7, p. 32; eq. 2.38, p. 45.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.ecef import _radii_rad
from more_transformations.casadi.utils import _from_rad, _scalar, _scalars, _to_rad, _wrap_pm_pi

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = ["llh_to_ned", "ned_to_llh", "llh_to_enu", "enu_to_llh"]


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
    """Geodetic point to flat-Earth NED relative to a reference.

    ``n = (mu - mu0)(R_M + h0)``, ``e = wrap(l - l0)(R_N + h0) cos(mu0)``, ``d = h0 - h``.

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
    Twin of `more_transformations.flat_earth.llh_to_ned`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.85-2.87, p. 35; Farrell (2008), eq. 2.38, p. 45.

    Examples
    --------
    >>> from more_transformations.casadi import flat_earth
    >>> [round(float(x), 3) for x in flat_earth.llh_to_ned(63.0, 10.0, 5.0, 63.0, 10.0, 0.0).nz]
    [0.0, 0.0, -5.0]
    """
    lat, lon, h, lat0, lon0, h0 = _scalars(lat=lat, lon=lon, h=h, lat0=lat0, lon0=lon0, h0=h0)
    mu, lam = _to_rad(lat, unit), _to_rad(lon, unit)
    mu0, lam0 = _to_rad(lat0, unit), _to_rad(lon0, unit)
    Rn, Rm = _radii_rad(mu0)
    return ca.vertcat(  # (Farrell 2008, eq. 2.38, p. 45, integrated locally; Fossen 2011, eqs. 2.85-2.87, p. 35)
        (mu - mu0) * (Rm + h0),
        _wrap_pm_pi(lam - lam0) * ((Rn + h0) * ca.cos(mu0)),
        h0 - h,
    )


def ned_to_llh(
    n: CasadiLike,
    e: CasadiLike,
    d: CasadiLike,
    lat0: CasadiLike,
    lon0: CasadiLike,
    h0: CasadiLike,
    *,
    unit: str = "deg",
) -> tuple[Casadi, Casadi, Casadi]:
    """Flat-Earth NED offset from a reference to a geodetic point.

    Parameters
    ----------
    n, e, d : SX, MX, DM or float
        Offset [m].
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
    unit : {"deg", "rad"}, optional

    Returns
    -------
    lat, lon, h : SX, MX or DM
        Latitude and longitude in ``unit`` (longitude in (-pi, pi] for ``"rad"``, (-180, 180] for ``"deg"``), height [m].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"deg"`` nor ``"rad"``.
        Also if an argument is not a scalar.
    TypeError
        If an argument is not a number.

    Notes
    -----
    Twin of `more_transformations.flat_earth.ned_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.85-2.87, p. 35; Farrell (2008), eq. 2.38, p. 45.
    """
    n, e, d, lat0, lon0, h0 = _scalars(n=n, e=e, d=d, lat0=lat0, lon0=lon0, h0=h0)
    mu0, lam0 = _to_rad(lat0, unit), _to_rad(lon0, unit)
    Rn, Rm = _radii_rad(mu0)
    dmu = n / (Rm + h0)  # inverse of the north arc length (Farrell 2008, eq. 2.38, p. 45)
    dlam = e / ((Rn + h0) * ca.cos(mu0))  # inverse of the east arc length (Farrell 2008, eq. 2.38, p. 45)
    lon = _wrap_pm_pi(lam0 + dlam)  # short way across the date line
    lat = mu0 + dmu
    return _from_rad(lat, unit), _from_rad(lon, unit), h0 - d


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
    """Geodetic point to flat-Earth ENU relative to a reference.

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
    Twin of `more_transformations.flat_earth.llh_to_enu`.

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
    unit: str = "deg",
) -> Casadi:
    """Flat-Earth ENU offset from a reference to a geodetic point.

    Parameters
    ----------
    e, n, u : SX, MX, DM or float
        Offset [m].
    lat0, lon0, h0 : SX, MX, DM or float
        The reference.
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
    Twin of `more_transformations.flat_earth.enu_to_llh`.

    References
    ----------
    .. [1] Fossen (2011), p. 17.
    """
    e, n, u = _scalar(e, "e"), _scalar(n, "n"), _scalar(u, "u")
    from more_transformations.casadi import frames

    ned = frames.enu_to_ned(ca.vertcat(e, n, u))
    return ned_to_llh(ned[0], ned[1], ned[2], lat0, lon0, h0, unit=unit)


class FlatEarth:
    """Namespace of the functions of `more_transformations.casadi.flat_earth`."""

    llh_to_ned = staticmethod(llh_to_ned)
    ned_to_llh = staticmethod(ned_to_llh)
    llh_to_enu = staticmethod(llh_to_enu)
    enu_to_llh = staticmethod(enu_to_llh)
