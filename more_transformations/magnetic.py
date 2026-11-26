"""Magnetic field and declination from the NOAA/BGS World Magnetic Model.

The declination is computed from the spherical-harmonic model of the main
geomagnetic field: the potential of eq. 4 of the WMM2025 report is summed for the
north, east and down components of the field, which are rotated from the geocentric
to the geodetic frame (eqs. 7-12 and 17), and the declination is
``D = atan2(Y, X)`` (eq. 19); `field_ned` also returns the field vector and the inclination. The decimal year is ``year + (day of year - 1) /
days in year``.

The declination, east positive, feeds
`more_transformations.attitude_determination.roll_pitch_yaw_static` (argument
``declination``, in radians) to turn magnetic heading into true heading.

Two models are available: the standard WMM (spherical-harmonic degree 12, core
field; Chulliat et al. 2025) and the high-resolution WMMHR (degree 133), which
adds the crustal field to the same core-field model. WMMHR-2025 is valid 2025.0
to 2030.0 only; outside that span `declination` raises ``ValueError`` and never
falls back to the standard model, because the two differ by up to about 0.5
degrees at 63 N. The standard model is selected from the date among the epochs
2010.0, 2015.0 (WMM2015v2), 2020.0 and 2025.0, each valid for five years.

The coefficient files are the ones published by NOAA's National Centers for
Environmental Information (US Government works, see ``data/README``) and are read from the
package data (``more_transformations/data``).

Notes
-----
With ``phi'`` the geocentric latitude, ``r`` the geocentric radius, ``lambda`` the
longitude, ``a = 6371200`` m the geomagnetic reference radius and ``x = sin
phi'``, the Schmidt semi-normalized functions of eq. 5 obey, for ``m >= 1``,

.. math::

   S_{m,m} = \\sqrt{\\frac{2m-1}{2m}}\\cos\\varphi' \\, S_{m-1,m-1}, \\qquad
   S_{n,m} = \\frac{(2n-1)\\,x\\,S_{n-1,m} - \\sqrt{(n-1)^2 - m^2}\\,S_{n-2,m}}
   {\\sqrt{n^2 - m^2}},

with ``S_{0,0} = 1`` and ``S_{1,1} = cos phi'``. The second relation is the
three-term recurrence of the Ferrers functions (DLMF 14.10.3) rewritten for the
normalization of eq. 5, which is the usual one of geomagnetism; the first follows
from ``P_{m,m} = (2m-1)!! cos^m phi'`` (eq. 5 and the examples of eq. 6). Differentiating
both relations with respect to ``phi'`` gives ``dS/dphi'`` without the division by
``cos phi'`` of eq. 16, and ``S_{n,m} / cos phi'`` obeys the same recurrences with the
start ``1`` for ``m = 1``; the components are therefore finite at the poles.

References
----------
.. [1] Chulliat, A., Brown, W., Beggan, C., Nair, M., Young, L., Boneh, N.,
   Watson, C., Perez, N. G., Meyer, B. and Paniccia, M. (2025). *The US/UK World
   Magnetic Model for 2025-2030: Technical Report*. NOAA National Centers for
   Environmental Information. doi:10.25923/prbc-s316. Section 1.2, eqs. 4-20
   (WMM2025 and WMMHR2025).
.. [2] Chulliat, A. et al. (2020). *The US/UK World Magnetic Model for
   2020-2025: Technical Report*. NOAA National Centers for Environmental
   Information and British Geological Survey. doi:10.25923/ytk1-yx35 (WMM2020).
.. [3] NIST Digital Library of Mathematical Functions, Release 1.2.
   https://dlmf.nist.gov/14.10, eq. 14.10.3.
"""

from __future__ import annotations

import math
from calendar import isleap as _isleap
from datetime import date as _Date, datetime as _Datetime, timezone as _timezone
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, Any, NamedTuple, Union, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations._shapes import flag as _flag, map_scalars
from more_transformations.constants import WGS84_A, WGS84_E2

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["declination", "field_ned", "decimal_year"]

DateLike = Union[float, int, _Date, _Datetime, None]

# Geomagnetic reference radius a of eq. 4 [m] (WMM2025 report, p. 12).
_A_REF = 6371200.0

# Standard-model epochs and their coefficient files; a model is valid from its epoch for five years.
_STANDARD_MODELS = (
    (2010.0, "WMM2010.COF"),
    (2015.0, "WMM2015v2.COF"),
    (2020.0, "WMM2020.COF"),
    (2025.0, "WMM2025.COF"),
)
_HIGH_RESOLUTION_MODEL = (2025.0, "WMMHR2025.COF")
_LIFE_SPAN = 5.0  # [years]


class _Model(NamedTuple):
    """Gauss coefficients of one model epoch, in nT and nT/yr, indexed ``[degree, order]``."""

    epoch: float
    nmax: int
    g: NDArray[np.float64]
    h: NDArray[np.float64]
    gdot: NDArray[np.float64]
    hdot: NDArray[np.float64]


@lru_cache(maxsize=None)
def _load_model(filename: str) -> _Model:
    """Read a coefficient file of the package data: a header, one line per ``(n, m)``, a terminator."""
    # the package directory is a plain one, whose joinpath takes several parts
    path = cast("Path", resources.files("more_transformations")).joinpath(
        "data", filename
    )
    text = path.read_text(encoding="ascii")
    lines = text.splitlines()
    epoch = float(lines[0].split()[0])
    rows: list[tuple[Any, ...]] = []
    for line in lines[1:]:
        fields = line.split()
        if len(fields) < 6:  # the terminator lines of the file
            break
        rows.append((int(fields[0]), int(fields[1]), *(float(v) for v in fields[2:6])))
    nmax = max(r[0] for r in rows)
    g, h, gdot, hdot = (np.zeros((nmax + 1, nmax + 1)) for _ in range(4))
    for n, m, gnm, hnm, gd, hd in rows:
        g[n, m], h[n, m], gdot[n, m], hdot[n, m] = gnm, hnm, gd, hd
    return _Model(epoch, nmax, g, h, gdot, hdot)


def _schmidt(
    nmax: int, sin_phi: float, cos_phi: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Schmidt semi-normalized functions of ``sin(phi')`` for all degrees and orders.

    Returns ``(S, dS, T)``, arrays indexed ``[n, m]``: ``S`` are the functions of eq. 5, ``dS``
    their derivative with respect to the geocentric latitude, and ``T = S / cos(phi')`` for ``m >= 1``.
    """
    S = np.zeros((nmax + 1, nmax + 1))
    dS = np.zeros_like(S)
    T = np.zeros_like(S)
    S[0, 0] = 1.0
    zero = np.zeros(nmax + 1)
    for n in range(1, nmax + 1):
        m = np.arange(n)  # orders below the degree: three-term recurrence (DLMF 14.10.3)
        den = np.sqrt(n * n - m * m)
        a = (2 * n - 1) / den
        b = np.sqrt((n - 1) ** 2 - m * m) / den
        s2, ds2, t2 = (S[n - 2], dS[n - 2], T[n - 2]) if n >= 2 else (zero, zero, zero)
        S[n, :n] = a * sin_phi * S[n - 1, :n] - b * s2[:n]
        dS[n, :n] = a * (cos_phi * S[n - 1, :n] + sin_phi * dS[n - 1, :n]) - b * ds2[:n]
        T[n, :n] = a * sin_phi * T[n - 1, :n] - b * t2[:n]
        if n == 1:  # S_{1,1} = cos(phi'), eq. 6 with eq. 5
            S[1, 1], dS[1, 1], T[1, 1] = cos_phi, -sin_phi, 1.0
        else:  # sectoral functions, from P_{n,n} = (2n-1)!! cos^n(phi')
            w = math.sqrt((2 * n - 1) / (2 * n))
            S[n, n] = w * cos_phi * S[n - 1, n - 1]
            dS[n, n] = w * (-sin_phi * S[n - 1, n - 1] + cos_phi * dS[n - 1, n - 1])
            T[n, n] = w * cos_phi * T[n - 1, n - 1]
    return S, dS, T


def _field(
    model: _Model, lat: float, lon: float, h: float, t: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Magnetic field vector and its secular variation at a geodetic position and date.

    Parameters
    ----------
    model : _Model
        Gauss coefficients.
    lat, lon : float
        Geodetic latitude and longitude [deg].
    h : float
        Height above the WGS-84 ellipsoid [m].
    t : float
        Decimal year.

    Returns
    -------
    field, rate : ndarray of shape (3,)
        ``(X, Y, Z)`` [nT] (north, east, down, geodetic frame) and ``(dX/dt, dY/dt, dZ/dt)`` [nT/yr].
    """
    phi, lam = math.radians(lat), math.radians(lon)
    sphi, cphi = math.sin(phi), math.cos(phi)
    # geodetic to geocentric spherical coordinates (WMM2025 report, eqs. 7 and 8)
    rc = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sphi * sphi)  # radius of the prime vertical
    p = (rc + h) * cphi
    z = (rc * (1.0 - WGS84_E2) + h) * sphi
    r = math.hypot(p, z)
    sin_phip, cos_phip = z / r, p / r  # sin(phi'), cos(phi')
    # Gauss coefficients at time t (eq. 9)
    dt = t - model.epoch
    g = model.g + dt * model.gdot
    hh = model.h + dt * model.hdot
    n = np.arange(model.nmax + 1)
    m = n
    cm, sm = np.cos(m * lam), np.sin(m * lam)
    ar = (_A_REF / r) ** (n + 2)  # (a / r)^(n+2) of eqs. 10-12
    S, dS, T = _schmidt(model.nmax, sin_phip, cos_phip)

    def components(gc: NDArray[np.float64], hc: NDArray[np.float64]) -> NDArray[np.float64]:
        c = gc * cm + hc * sm  # g cos(m lam) + h sin(m lam)
        d = gc * sm - hc * cm  # g sin(m lam) - h cos(m lam)
        x_ = -np.sum(ar * np.sum(c * dS, axis=1))  # eqs. 10 and 13
        y_ = np.sum(ar * np.sum(m * d * T, axis=1))  # eqs. 11 and 14 (S / cos(phi') = T)
        z_ = -np.sum((n + 1) * ar * np.sum(c * S, axis=1))  # eqs. 12 and 15
        return np.array([x_, y_, z_])

    xyz = components(g, hh)
    rate = components(model.gdot, model.hdot)
    # rotation from the geocentric to the geodetic frame (eqs. 17 and 18)
    psi = math.atan2(z, p) - phi  # phi' - phi
    cd, sd = math.cos(psi), math.sin(psi)

    def rotate(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([v[0] * cd - v[2] * sd, v[1], v[0] * sd + v[2] * cd])

    return rotate(xyz), rotate(rate)


def decimal_year(when: DateLike = None) -> float:
    """Decimal year of a date.

    One date per call; a date has no component axis.

    Parameters
    ----------
    when : datetime.date, datetime.datetime, float or None, optional
        A date or datetime, or a decimal year, which is passed through.
        ``None`` means today's date in UTC (the WMM time scale is UTC, so the local date, which can be a day
        ahead or behind, is not used).

    Returns
    -------
    float
        ``year + (day of year - 1) / days in year``, with 365 or 366 days from the Gregorian leap-year rule,
        so every date of year 1 to 9999 is accepted.

    Raises
    ------
    TypeError
        If ``when`` is not a date, a datetime, a number or ``None``.

    Examples
    --------
    >>> import datetime
    >>> from more_transformations import magnetic
    >>> magnetic.decimal_year(datetime.date(2026, 7, 2))
    2026.4986301369863
    >>> magnetic.decimal_year(2026.25)
    2026.25
    """
    if when is None:
        when = _Datetime.now(_timezone.utc).date()  # WMM dates are UTC; date.today() is the local date
    if isinstance(when, (int, float)):
        return float(when)
    if not isinstance(when, _Date):  # a datetime is a date
        raise TypeError(f"when must be a date, a datetime, a number or None, got {type(when).__name__}")
    if isinstance(when, _Datetime):
        when = when.date()
    year_start = _Date(when.year, 1, 1).toordinal()
    days_in_year = 366 if _isleap(when.year) else 365  # not date(year + 1, 1, 1), which does not exist in 9999
    return when.year + (when.toordinal() - year_start) / days_in_year


def _select_model(t: float, high_resolution: bool) -> _Model:
    """Coefficients valid at decimal year ``t``; ``ValueError`` outside every model."""
    high_resolution = _flag(high_resolution, "high_resolution")
    if high_resolution:
        epoch, filename = _HIGH_RESOLUTION_MODEL
        if not epoch <= t <= epoch + _LIFE_SPAN:
            raise ValueError(
                f"WMMHR is valid from {epoch} to {epoch + _LIFE_SPAN}; no high-resolution model for {t}"
            )
        return _load_model(filename)
    for epoch, filename in reversed(_STANDARD_MODELS):
        if epoch <= t:
            if t - epoch > _LIFE_SPAN:
                break
            return _load_model(filename)
    raise ValueError(f"There are no coefficients for the date {t}")


def declination(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike = 0.0,
    *,
    date: DateLike = None,
    high_resolution: bool = False,
    unit: str = "deg",
) -> Any:
    """Magnetic declination at a position and date, east positive.

    True heading = magnetic heading + declination.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        WGS-84 latitude and longitude, in ``unit``.
    h : float or array_like, shape (N,), optional
        Height above the WGS-84 ellipsoid [m].
    date : datetime.date, datetime.datetime, float or None, optional
        Evaluation date or decimal year, one for the whole call; today by default. For the standard
        model the matching WMM coefficient epoch is selected automatically.
    high_resolution : bool, optional
        ``False``: standard WMM (degree 12). ``True``: WMMHR (degree 133,
        crustal field included), valid 2025.0 to 2030.0.
    unit : {"deg", "rad"}, optional
        Unit of ``lat``, ``lon`` and of the returned declination.

    Returns
    -------
    float or numpy.ndarray, shape (N,)
        Declination, east positive, in ``unit``.

    Raises
    ------
    ValueError
        If ``unit`` is invalid, ``high_resolution=True`` and ``date`` is
        outside 2025.0 to 2030.0 (there is no fall-back to another model), or
        no standard-model coefficients exist for the date (before 2010.0 or
        after 2030.0),
        or ``lat``, ``lon`` or ``h`` is NaN or infinite, or ``|lat|`` exceeds 90 degrees (pi / 2 radians)
        (the error names the argument; one refused element refuses the whole call).

    Notes
    -----
    The field components are the spherical-harmonic sums of eqs. 10-12 of the
    WMM2025 report at the geocentric position of eq. 7, rotated to the geodetic
    frame by eq. 17; the declination is ``atan2(Y, X)`` (eq. 19). The Schmidt
    semi-normalized functions are formed by recurrence; the module notes give
    them. Near the magnetic poles the horizontal field vanishes and the
    declination is not defined to useful accuracy.

    References
    ----------
    .. [1] Chulliat, A. et al. (2025). *The US/UK World Magnetic Model for 2025-2030: Technical
       Report*. NOAA National Centers for Environmental Information. doi:10.25923/prbc-s316.
       Eqs. 4-19.

    Examples
    --------
    >>> from more_transformations import magnetic
    >>> d = magnetic.declination(63.43, 10.40, date=2026.5)
    >>> 0.0 < d < 10.0
    True
    """
    return field_ned(lat, lon, h, date=date, high_resolution=high_resolution, unit=unit)[1]


def field_ned(
    lat: ArrayLike,
    lon: ArrayLike,
    h: ArrayLike = 0.0,
    *,
    date: DateLike = None,
    high_resolution: bool = False,
    unit: str = "deg",
) -> tuple[Any, Any, Any]:
    """Magnetic field vector in NED, with its declination and inclination.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        WGS-84 latitude and longitude, in ``unit``.
    h : float or array_like, shape (N,), optional
        Height above the WGS-84 ellipsoid [m].
    date : datetime.date, datetime.datetime, float or None, optional
        Evaluation date or decimal year, one for the whole call; today by
        default. For the standard model the matching WMM coefficient epoch is
        selected automatically.
    high_resolution : bool, optional
        ``False``: standard WMM (degree 12). ``True``: WMMHR (degree 133,
        crustal field included), valid 2025.0 to 2030.0.
    unit : {"deg", "rad"}, optional
        Unit of ``lat``, ``lon`` and of the returned angles.

    Returns
    -------
    B : numpy.ndarray, shape (3,) or (N, 3)
        Main field in the NED axes ``[X, Y, Z]`` (north, east, down) [nT].
    declination : float or numpy.ndarray, shape (N,)
        Declination ``D = atan2(Y, X)``, east positive, in ``unit``.
    inclination : float or numpy.ndarray, shape (N,)
        Inclination ``I = atan2(Z, H)`` with the horizontal intensity
        ``H = sqrt(X^2 + Y^2)``, positive downward, in ``unit``.

    Raises
    ------
    ValueError
        If ``unit`` is invalid, ``high_resolution=True`` and ``date`` is
        outside 2025.0 to 2030.0 (there is no fall-back to another model), or
        no standard-model coefficients exist for the date (before 2010.0 or
        after 2030.0),
        or ``lat``, ``lon`` or ``h`` is NaN or infinite, or ``|lat|`` exceeds 90 degrees (pi / 2 radians)
        (the error names the argument; one refused element refuses the whole call).

    Notes
    -----
    The components are the spherical-harmonic sums of eqs. 10-12 of the WMM2025
    report at the geocentric position of eq. 7, rotated to the geodetic frame by
    eq. 17; the angles are those of eq. 19. The coefficient set is chosen once
    from ``date``. Near the magnetic poles the horizontal field vanishes and
    the declination is not defined to useful accuracy.

    References
    ----------
    .. [1] Chulliat, A. et al. (2025). *The US/UK World Magnetic Model for 2025-2030: Technical
       Report*. NOAA National Centers for Environmental Information. doi:10.25923/prbc-s316.
       Eqs. 4-19.

    Examples
    --------
    >>> from more_transformations import magnetic
    >>> B, D, I = magnetic.field_ned(63.43, 10.40, date=2026.5)
    >>> B.shape, 0.0 < D < 10.0, 70.0 < I < 85.0
    ((3,), True, True)
    """
    if unit not in ("deg", "rad"):
        raise ValueError("Unit must be 'deg' or 'rad'.")
    t = decimal_year(date)
    model = _select_model(t, high_resolution)

    lat_limit = 90.0 if unit == "deg" else math.pi / 2.0

    def one(la: float, lo: float, hh: float) -> tuple[float, float, float, float, float]:
        for name, v in (("lat", la), ("lon", lo), ("h", hh)):
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v}")
        if abs(la) > lat_limit:
            raise ValueError(f"lat must be within [-{lat_limit:g}, {lat_limit:g}] {unit}, got {la}")
        if unit == "rad":
            la, lo = math.degrees(la), math.degrees(lo)
        x, y, z = _field(model, la, lo, hh, t)[0]
        d = math.atan2(y, x)  # eq. 19
        i = math.atan2(z, math.hypot(x, y))  # eq. 19
        if unit == "deg":
            d, i = math.degrees(d), math.degrees(i)
        return x, y, z, d, i

    x, y, z, d, i = map_scalars(one, lat, lon, h, n_out=5)
    return np.stack([x, y, z], axis=-1), d, i


class Magnetic:
    """Namespace of the functions of `more_transformations.magnetic`."""

    declination = staticmethod(declination)
    field_ned = staticmethod(field_ned)
    decimal_year = staticmethod(decimal_year)
