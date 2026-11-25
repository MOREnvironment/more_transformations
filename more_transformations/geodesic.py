"""Geodesic distance, bearing and destination, and degree formats.

Geodetic coordinates are ``(lat, lon)`` in degrees (radians with
``unit="rad"``). A point comes first and the reference after it. Bearings are
clockwise from north and are in ``unit`` too.

Equations (``model="sphere"``, radius ``R``):

* distance (haversine form): ``a = sin^2(dphi/2) + cos phi1 cos phi2
  sin^2(dlambda/2)``, ``sin(c/2) = sqrt(a)`` (Snyder 1987, eq. 5-3a, p. 30),
  evaluated as ``c = 2 atan2(sqrt(a), sqrt(1 - a))``, ``d = R c``;
* initial bearing ``atan2(sin dlambda cos phi2, cos phi1 sin phi2 - sin phi1
  cos phi2 cos dlambda)`` (Snyder 1987, eq. 5-4b, p. 30), normalised to
  ``[0, 2 pi)`` (``[0, 360)`` in degrees);
* destination: ``sin phi2 = sin phi1 cos delta + cos phi1 sin delta cos
  theta`` (Snyder 1987, eq. 5-5, p. 31), ``lambda2 = lambda1 + atan2(sin
  theta sin delta cos phi1, cos delta - sin phi1 sin phi2)``, ``delta = d /
  R`` (eq. 5-6, p. 31, with the numerator and denominator multiplied by
  ``cos phi1 > 0`` and eq. 5-5 substituted);
* degrees, minutes, seconds: ``deg + min/60 + sec/3600`` (the definition of
  the sexagesimal units).

``model="wgs84"`` solves the direct and the inverse geodesic problem on the
WGS-84 ellipsoid with the algorithms of Karney (2013), in NumPy-free scalar
arithmetic and with no further dependency. The geodesic is mapped on an
auxiliary sphere (Karney 2013, eqs. 5-14); distance and longitude are Fourier
series in the sixth order of the flattening (eqs. 15-26); the inverse problem is
a root search on the azimuth by Newton's method (eqs. 44-57). The solver
reaches round-off accuracy for any pair of points, including nearly antipodal
and meridional ones.

References
----------
.. [1] Snyder, J. P. (1987). *Map Projections: A Working Manual*. U.S.
   Geological Survey Professional Paper 1395. Eqs. 5-3a, 5-4b, 5-5, 5-6,
   pp. 30-31.
.. [2] Karney, C. F. F. (2013). Algorithms for geodesics. *Journal of
   Geodesy*, 87(1), 43-55. doi:10.1007/s00190-012-0578-z, arXiv:1109.4448.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

from numpy.typing import ArrayLike

from more_transformations._shapes import check_wrap as _check_wrap, map_scalars, real_scalar as _real_scalar
from more_transformations.constants import (
    EARTH_RADIUS_M,
    WGS84_A,
    WGS84_E2,
    WGS84_EP2,
    WGS84_F,
    WGS84_INV_F,
)
from more_transformations.kernels import ssa, ssa_deg, wrap_0_2pi, wrap_0_360

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "bearing_and_range",
    "destination",
    "dms_to_decimal",
    "decimal_to_dms",
    "decimal_to_dm",
]

# ----------------------------------------------------------------------------
# WGS-84 geodesics (Karney 2013). Angles of the solver are in degrees at the
# interface and in radians inside; the auxiliary-sphere quantities carry the
# names of the paper: beta (reduced latitude), alpha (azimuth), sigma (arc
# length), omega (spherical longitude), eps (the expansion parameter).
# ----------------------------------------------------------------------------

_F = WGS84_F
_F1 = 1.0 - WGS84_F  # b / a
_N = WGS84_F / (2.0 - WGS84_F)  # third flattening n (Karney 2013, eq. 2)
# b = a (1 - f) as an unevaluated sum of two doubles: the distance and the arc are related by
# b A1 (eq. 7), and the rounding of a single double for b would be the largest error of the solver
# for long geodesics
_B_EXACT = Fraction(int(WGS84_A)) * (1 - 1 / Fraction(repr(WGS84_INV_F)))
_B_HI = float(_B_EXACT)
_B_LO = float(_B_EXACT - Fraction(_B_HI))
_TINY = math.sqrt(sys.float_info.min)  # keeps cos(beta) of a pole away from zero
_NEWTON_MAX = 80
_V_TOL = 4.4e-16  # accepted error of lambda_12 [rad]: 2 ulp of pi
_V_NOISE = 4e-15  # accepted after _NOISE_ITER iterations if lambda_12 is at its round-off
_NOISE_ITER = 40
_ANGLE_RES = 4.5e-16  # resolution of an azimuth kept as an angle, 2 ulp of pi / 2
_SHORT_LINE = 5e-5  # sin(sigma_12) below which the great circle of eqs. 49-51 is the solution


def _horner(x: float, coeffs: Sequence[float]) -> float:
    """Polynomial ``coeffs[0] + coeffs[1] x + ...`` by Horner's rule."""
    r = 0.0
    for c in reversed(coeffs):
        r = r * x + c
    return r


def _a1(eps: float) -> float:
    # (Karney 2013, eq. 17, p. 3)
    return _horner(eps * eps, (1.0, 1 / 4, 1 / 64, 1 / 256)) / (1.0 - eps)


def _a1m1(eps: float) -> float:
    """``A1 - 1`` without cancellation: ``A1 = (1 + t) / (1 - eps)`` (eq. 17)."""
    t = eps * eps * _horner(eps * eps, (1 / 4, 1 / 64, 1 / 256))
    return (t + eps) / (1.0 - eps)


def _two_sum(a: float, b: float) -> tuple[float, float]:
    """``a + b`` as a rounded sum and its exact rounding error."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _two_prod(a: float, b: float) -> tuple[float, float]:
    """``a * b`` as a rounded product and its exact rounding error (Dekker's product)."""
    p = a * b
    ca, cb = 134217729.0 * a, 134217729.0 * b  # 2^27 + 1 splits a double into two halves of 26 bits
    ah = ca - (ca - a)
    bh = cb - (cb - b)
    al, bl = a - ah, b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _b_a1(eps: float) -> tuple[float, float]:
    """``b A1`` (eq. 7) as an unevaluated sum ``(hi, lo)`` of two doubles."""
    a1m1 = _a1m1(eps)
    return _two_sum(_B_HI, _B_LO + _B_HI * a1m1 + _B_LO * a1m1)


def _a2(eps: float) -> float:
    # (Karney 2013, eq. 42, p. 4)
    return (1.0 - eps) * _horner(eps * eps, (1.0, 1 / 4, 9 / 64, 25 / 256))


def _c1(eps: float) -> tuple[float, ...]:
    # C_1l, l = 1..6 (Karney 2013, eq. 18, p. 3)
    e2 = eps * eps
    return (
        eps * _horner(e2, (-1 / 2, 3 / 16, -1 / 32)),
        eps**2 * _horner(e2, (-1 / 16, 1 / 32, -9 / 2048)),
        eps**3 * _horner(e2, (-1 / 48, 3 / 256)),
        eps**4 * _horner(e2, (-5 / 512, 3 / 512)),
        eps**5 * (-7 / 1280),
        eps**6 * (-7 / 2048),
    )


def _c1p(eps: float) -> tuple[float, ...]:
    # C'_1l, l = 1..6, the inverse of the series of eq. 15 (Karney 2013, eq. 21, p. 3)
    e2 = eps * eps
    return (
        eps * _horner(e2, (1 / 2, -9 / 32, 205 / 1536)),
        eps**2 * _horner(e2, (5 / 16, -37 / 96, 1335 / 4096)),
        eps**3 * _horner(e2, (29 / 96, -75 / 128)),
        eps**4 * _horner(e2, (539 / 1536, -2391 / 2560)),
        eps**5 * (3467 / 7680),
        eps**6 * (38081 / 61440),
    )


def _c2(eps: float) -> tuple[float, ...]:
    # C_2l, l = 1..6 (Karney 2013, eq. 43, p. 4)
    e2 = eps * eps
    return (
        eps * _horner(e2, (1 / 2, 1 / 16, 1 / 32)),
        eps**2 * _horner(e2, (3 / 16, 1 / 32, 35 / 2048)),
        eps**3 * _horner(e2, (5 / 48, 5 / 256)),
        eps**4 * _horner(e2, (35 / 512, 7 / 512)),
        eps**5 * (63 / 1280),
        eps**6 * (77 / 2048),
    )


# A_3 and C_3l as series in eps whose coefficients are polynomials in n
# (Karney 2013, eqs. 24 and 25, p. 3): each row lists, for one power of eps,
# the coefficients of 1, n, n^2 (the derivation of the paper to total order 5
# in eps and n).
_A3_ROWS = (
    (1.0,),
    (-1 / 2, 1 / 2),
    (-1 / 4, -1 / 8, 3 / 8),
    (-1 / 16, -3 / 16, -1 / 16),
    (-3 / 64, -1 / 32),
    (-3 / 128,),
)
_C3_ROWS = (
    # C_31: eps^1 ... eps^5
    (
        (1 / 4, -1 / 4),
        (1 / 8, 0.0, -1 / 8),
        (3 / 64, 3 / 64, -1 / 64),
        (5 / 128, 1 / 64),
        (3 / 128,),
    ),
    # C_32: eps^2 ... eps^5
    ((1 / 16, -3 / 32, 1 / 32), (3 / 64, -1 / 32, -3 / 64), (3 / 128, 1 / 128), (5 / 256,)),
    # C_33: eps^3 ... eps^5
    ((5 / 192, -3 / 64, 5 / 192), (3 / 128, -5 / 192), (7 / 512,)),
    # C_34: eps^4, eps^5
    ((7 / 512, -7 / 256), (7 / 512,)),
    # C_35: eps^5
    ((21 / 2560,),),
)


def _at_n(rows: Sequence[Sequence[float]], n: float) -> tuple[float, ...]:
    """Coefficients of the powers of eps of a series, evaluated at the flattening n."""
    return tuple(_horner(n, row) for row in rows)


# The parenthesised expressions of eqs. 24 and 25 depend on n only: evaluated once.
_A3_COEFFS = _at_n(_A3_ROWS, _N)
_C3_COEFFS = tuple(_at_n(rows, _N) for rows in _C3_ROWS)


def _a3(eps: float) -> float:
    return _horner(eps, _A3_COEFFS)


def _c3(eps: float) -> tuple[float, ...]:
    # C_3l, l = 1..5: the first power of eps of C_3l is eps^l
    return tuple(eps ** (l + 1) * _horner(eps, coeffs) for l, coeffs in enumerate(_C3_COEFFS))


def _sin_series(ssig: float, csig: float, c: Sequence[float]) -> float:
    """``sum_l c[l-1] sin(2 l sigma)`` by Clenshaw summation (Karney 2013, sect. 7).

    ``ssig`` and ``csig`` are ``sin(sigma)`` and ``cos(sigma)``.
    """
    y = 2.0 * (csig - ssig) * (csig + ssig)  # 2 cos(2 sigma)
    b1 = b2 = 0.0
    for ck in reversed(c):
        b1, b2 = ck + y * b1 - b2, b1
    return 2.0 * ssig * csig * b1  # sin(2 sigma) * b_1


def _norm(s: float, c: float) -> tuple[float, float]:
    """The pair ``(s, c)`` scaled to unit length."""
    r = math.hypot(s, c)
    return s / r, c / r


def _ang_diff(x: float, y: float) -> float:
    """``y - x`` in degrees reduced to ``[-180, 180]``, with a single final rounding."""
    s, e = _two_sum(math.remainder(-x, 360.0), math.remainder(y, 360.0))
    d = math.remainder(s, 360.0)
    d, e = _two_sum(d, e)
    if d == 180.0 and e > 0.0:
        d = -180.0
    return d + e


def _sincosd(x: float) -> tuple[float, float]:
    """``(sin x, cos x)`` for ``x`` in degrees, exact at multiples of 90 degrees."""
    r = math.remainder(x, 90.0)  # exact, in [-45, 45]
    q = int(round((x - r) / 90.0)) % 4
    rr = math.radians(r)
    s, c = math.sin(rr), math.cos(rr)
    if q == 0:
        return s, c
    if q == 1:
        return c, -s
    if q == 2:
        return -s, -c
    return -c, s


def _lambda12(
    sbet1: float, cbet1: float, sbet2: float, cbet2: float, salp1: float, calp1: float
) -> tuple[float, float, float, float, float, float, float, float]:
    """Hybrid geodesic problem: from point 1 with azimuth ``alpha_1`` to the first crossing of the
    parallel of point 2.

    Returns ``(lam12, salp2, calp2, sig12, s12x, m12b, dlam12, eps)``: the longitude
    difference ``lambda_12`` [rad], ``sin`` and ``cos`` of the azimuth at point 2, the
    arc ``sigma_12``, the bracket ``(I1(sigma_2) - I1(sigma_1)) / A1`` of eq. 15
    (``s_12 = b A1 s12x``), the reduced length ``m_12 / b``, the derivative
    ``d lambda_12 / d alpha_1`` and the expansion parameter.
    """
    if sbet1 == 0.0 and calp1 == 0.0:
        calp1 = -_TINY  # eq. 11 is indeterminate for an equatorial start: take the limit
    # Clairaut (Karney 2013, eqs. 5, 10): sin(a0) = sin(a1) cos(b1)
    salp0 = salp1 * cbet1
    calp0 = math.hypot(calp1, salp1 * sbet1)  # eq. 10
    # point 1: eqs. 11 and 12
    ssig1, csig1 = _norm(sbet1, calp1 * cbet1)
    somg1, comg1 = _norm(salp0 * sbet1, calp1 * cbet1)
    # point 2: sin(a2) cos(b2) = sin(a0) (eq. 5); cos(a2) from eq. 45
    salp2 = salp0 / cbet2 if cbet2 != cbet1 else salp1
    if cbet2 != cbet1 or abs(sbet2) != -sbet1:
        if cbet1 < -sbet1:
            dc2 = (cbet2 - cbet1) * (cbet1 + cbet2)  # cos^2(b2) - cos^2(b1)
        else:
            dc2 = (sbet1 - sbet2) * (sbet1 + sbet2)  # the same, from sin^2(b1) - sin^2(b2)
        calp2 = math.sqrt((calp1 * cbet1) ** 2 + dc2) / cbet2  # eq. 45
    else:
        calp2 = abs(calp1)
    ssig2, csig2 = _norm(sbet2, calp2 * cbet2)  # eq. 11
    somg2, comg2 = _norm(salp0 * sbet2, calp2 * cbet2)  # eq. 12
    sig12 = math.atan2(max(0.0, csig1 * ssig2 - ssig1 * csig2), csig1 * csig2 + ssig1 * ssig2)
    omg12 = math.atan2(max(0.0, comg1 * somg2 - somg1 * comg2), comg1 * comg2 + somg1 * somg2)
    # expansion parameter (eqs. 9 and 16): k^2 = e'^2 cos^2(a0), eps = k^2 / (sqrt(1 + k^2) + 1)^2
    k2 = WGS84_EP2 * calp0 * calp0
    eps = k2 / (math.sqrt(1.0 + k2) + 1.0) ** 2
    # longitude, eq. 8 with the series of eq. 23: lambda_12 = omega_12 - f sin(a0) [I3(s2) - I3(s1)]
    c3 = _c3(eps)
    lam12 = omg12 - _F * salp0 * _a3(eps) * (
        sig12 + (_sin_series(ssig2, csig2, c3) - _sin_series(ssig1, csig1, c3))
    )
    # distance, eq. 7 with the series of eq. 15
    c1 = _c1(eps)
    db1 = _sin_series(ssig2, csig2, c1) - _sin_series(ssig1, csig1, c1)
    s12x = sig12 + db1
    # reduced length, eqs. 38, 40 and 41: J = I1 - I2
    c2 = _c2(eps)
    db2 = _sin_series(ssig2, csig2, c2) - _sin_series(ssig1, csig1, c2)
    a1, a2 = _a1(eps), _a2(eps)
    dj = (a1 - a2) * sig12 + (a1 * db1 - a2 * db2)  # J(sigma_2) - J(sigma_1)
    dn1 = math.sqrt(1.0 + k2 * ssig1 * ssig1)
    dn2 = math.sqrt(1.0 + k2 * ssig2 * ssig2)
    m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * dj
    # d lambda_12 / d alpha_1: eq. 46; its limit for cos(alpha_2) = 0: eq. 47
    # (the branch of the increasing side)
    if calp2 == 0.0:
        dlam12 = -2.0 * _F1 * dn1 / sbet1
    else:
        dlam12 = _F1 * m12b / (calp2 * cbet2)  # m_12 / a = (b / a) m12b
    return lam12, salp2, calp2, sig12, s12x, m12b, dlam12, eps


def _distance(eps: float, s12x: float) -> float:
    """Distance ``s_12 = b A1 s12x`` (Karney 2013, eqs. 7, 15), rounded once."""
    hi, lo = _b_a1(eps)
    p, e = _two_prod(hi, s12x)
    return p + (e + lo * s12x)


def _astroid_start(x: float, y: float) -> tuple[float, float]:
    """Starting azimuth ``(sin, cos)`` for nearly antipodal points (Karney 2013, eqs. 54-57).

    ``(x, y)`` are the scaled coordinates of point 2 around the antipode of
    point 1 (eq. 53), with ``x <= 0`` and ``y <= 0``.
    """
    if y == 0.0:
        # eq. 57, the limit y -> 0; the root of eq. 55 vanishes
        return -x, -math.sqrt(max(0.0, 1.0 - x * x))
    # positive root of mu^4 + 2 mu^3 + (1 - x^2 - y^2) mu^2 - 2 y^2 mu - y^2 = 0 (eq. 55):
    # unique by Descartes' rule of signs, found by bisection
    q = 1.0 - x * x - y * y
    y2 = y * y

    def poly(mu: float) -> float:
        return (((mu + 2.0) * mu + q) * mu - 2.0 * y2) * mu - y2

    lo, hi = 0.0, 1.0
    while poly(hi) < 0.0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if poly(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-17 * hi:
            break
    mu = 0.5 * (lo + hi)
    # eq. 56: alpha_1 = ph(y / mu - i x / (1 + mu))
    return -x / (1.0 + mu), y / mu


def _inverse_wgs84(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> tuple[float, float, float]:
    """Inverse geodesic problem on WGS-84, angles in degrees.

    Returns ``(s12, azi1, azi2)``: the shortest distance [m] and the azimuths,
    clockwise from north, at the first and at the second point, in
    ``[-180, 180]`` degrees (Karney 2013, sects. 4 and 5).
    """
    if abs(lat1) > 90.0 or abs(lat2) > 90.0:
        return math.nan, math.nan, math.nan
    # canonical configuration (eq. 44): lat1 <= 0, lat1 <= lat2 <= -lat1, 0 <= lon12 <= 180
    lon12 = _ang_diff(lon1, lon2)
    lonsign = 1.0 if lon12 >= 0.0 else -1.0
    lon12 *= lonsign
    swapp = -1.0 if abs(lat1) < abs(lat2) else 1.0
    if swapp < 0.0:
        lonsign = -lonsign
        lat1, lat2 = lat2, lat1
    latsign = 1.0 if lat1 < 0.0 else -1.0
    lat1 *= latsign
    lat2 *= latsign
    # reduced latitudes, eq. 6: tan(beta) = (1 - f) tan(phi)
    sbet1, cbet1 = _sincosd(lat1)
    sbet1, cbet1 = _norm(_F1 * sbet1, cbet1)
    cbet1 = max(_TINY, cbet1)
    sbet2, cbet2 = _sincosd(lat2)
    sbet2, cbet2 = _norm(_F1 * sbet2, cbet2)
    cbet2 = max(_TINY, cbet2)
    slam12, clam12 = _sincosd(lon12)
    lam12 = math.radians(lon12)

    salp1 = calp1 = salp2 = calp2 = math.nan
    s12 = math.nan
    solved = False
    if lat1 == -90.0 or slam12 == 0.0:
        # meridional geodesic: alpha_1 = lambda_12 (0 or 180 degrees; at a pole also lambda_12)
        salp1, calp1 = slam12, clam12
        _, salp2, calp2, sig12, s12x, m12b, _, eps = _lambda12(
            sbet1, cbet1, sbet2, cbet2, salp1, calp1
        )
        s12 = _distance(eps, s12x)
        if sig12 < 1.0 or m12b >= 0.0:  # no conjugate point passed: this is the shortest geodesic
            if sig12 < 3.0 * _TINY or (sig12 < 2.220446049250313e-16 and (s12 < 0.0 or m12b < 0.0)):
                s12 = 0.0
            solved = True
    if not solved and sbet1 == 0.0 and 180.0 - lon12 >= _F * 180.0:
        # equatorial geodesic, along the equator of length a * lambda_12
        salp1 = salp2 = 1.0
        calp1 = calp2 = 0.0
        s12 = WGS84_A * lam12
        solved = True
    if not solved:
        # start (sect. 5): omega_12 = lambda_12 / wbar (eq. 48), great circle of eqs. 49-51
        wbar = math.sqrt(1.0 - WGS84_E2 * (0.5 * (cbet1 + cbet2)) ** 2)
        omg12 = lam12 / wbar
        somg12, comg12 = math.sin(omg12), math.cos(omg12)
        sbet12 = sbet2 * cbet1 - cbet2 * sbet1
        sbet12a = sbet2 * cbet1 + cbet2 * sbet1
        salp1 = cbet2 * somg12  # imaginary part of z1
        if comg12 >= 0.0:  # real part of z1 = cb1 sb2 - sb1 cb2 cos(omega_12), without cancellation
            calp1 = sbet12 + cbet2 * sbet1 * somg12 * somg12 / (1.0 + comg12)
        else:
            calp1 = sbet12a - cbet2 * sbet1 * somg12 * somg12 / (1.0 - comg12)
        ssig12 = math.hypot(salp1, calp1)
        csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12  # eq. 51
        if csig12 >= 0.0 and ssig12 < _SHORT_LINE:
            # short line: the great circle of the auxiliary sphere is the solution (Table 3)
            salp2 = cbet1 * somg12  # imaginary part of z2
            if comg12 >= 0.0:  # real part of z2 = cb1 sb2 cos(omega_12) - sb1 cb2
                calp2 = sbet12 - cbet1 * sbet2 * somg12 * somg12 / (1.0 + comg12)
            else:
                calp2 = -sbet12a + cbet1 * sbet2 * somg12 * somg12 / (1.0 - comg12)
            salp1, calp1 = _norm(salp1, calp1)
            salp2, calp2 = _norm(salp2, calp2)
            s12 = WGS84_A * wbar * math.atan2(ssig12, csig12)  # eq. 51
            solved = True
        elif csig12 < 0.0 and ssig12 < 6.0 * abs(_N) * math.pi * cbet1 * cbet1:
            # nearly antipodal: the astroid of eqs. 52-57 (scaled coordinates of eq. 53)
            lamx = math.atan2(-slam12, -clam12)  # lambda_12 - pi
            x = lamx / (_F * math.pi * cbet1)
            y = math.atan2(sbet12a, cbet2 * cbet1 - sbet2 * sbet1) / (_F * math.pi * cbet1 * cbet1)
            salp1, calp1 = _astroid_start(x, y)
        if not solved:
            salp1, calp1 = _norm(max(salp1, _TINY), calp1)  # alpha_1 lies in [0, pi] (eq. 44)
    if not solved:
        # Newton's method on alpha_1 for the longitude (sect. 4), kept inside a bracket
        # [alpha_a, alpha_b] of the increasing function lambda_12(alpha_1)
        alpha_a, alpha_b = 0.0, math.pi
        for it in range(_NEWTON_MAX):
            lam, salp2, calp2, sig12, s12x, m12b, dlam, eps = _lambda12(
                sbet1, cbet1, sbet2, cbet2, salp1, calp1
            )
            v = lam - lam12
            # converged when lambda_12 agrees to round-off; the looser bound only ends a search that
            # is stuck at the noise of the evaluation
            if not abs(v) > (_V_TOL if it < _NOISE_ITER else _V_NOISE):
                break
            alpha = math.atan2(salp1, calp1)
            if v > 0.0:
                alpha_b = min(alpha_b, alpha)
            else:
                alpha_a = max(alpha_a, alpha)
            dalp = -v / dlam if dlam > 0.0 else math.nan  # Newton step
            # room left in the direction of the step
            room = (alpha - alpha_a) if v > 0.0 else (alpha_b - alpha)
            if not (abs(dalp) < math.pi and (abs(dalp) <= room or abs(dalp) < _ANGLE_RES)):
                # Newton left the bracket (lambda_12 is monotone): bisect
                dalp = 0.5 * (alpha_a + alpha_b) - alpha
            # rotate (sin, cos) by the step, which keeps the resolution near alpha_1 = 90 degrees
            sd, cd = math.sin(dalp), math.cos(dalp)
            salp1, calp1 = _norm(salp1 * cd + calp1 * sd, calp1 * cd - salp1 * sd)
        s12 = _distance(eps, s12x)
    # back to the original configuration (eq. 44): undo the swap and the reflections
    if swapp < 0.0:
        salp1, salp2 = salp2, salp1
        calp1, calp2 = calp2, calp1
    salp1 *= swapp * lonsign
    calp1 *= swapp * latsign
    salp2 *= swapp * lonsign
    calp2 *= swapp * latsign
    return s12, math.degrees(math.atan2(salp1, calp1)), math.degrees(math.atan2(salp2, calp2))


def _direct_wgs84(lat1: float, lon1: float, azi1: float, s12: float) -> tuple[float, float, float]:
    """Direct geodesic problem on WGS-84, angles in degrees.

    Returns ``(lat2, lon2, azi2)`` of the point at distance ``s12`` [m] along the geodesic
    that leaves ``(lat1, lon1)`` with azimuth ``azi1`` (Karney 2013, sect. 2); ``lon2`` is
    in ``[-180, 180]`` and ``azi2``, the azimuth of the geodesic at the end, in ``[-180, 180]``.
    """
    if abs(lat1) > 90.0:
        return math.nan, math.nan, math.nan
    salp1, calp1 = _sincosd(azi1)
    sbet1, cbet1 = _sincosd(lat1)
    sbet1, cbet1 = _norm(_F1 * sbet1, cbet1)  # eq. 6
    cbet1 = max(_TINY, cbet1)
    # triangle NEA, eqs. 5, 10, 11, 12
    salp0 = salp1 * cbet1
    calp0 = math.hypot(calp1, salp1 * sbet1)
    if sbet1 == 0.0 and calp1 == 0.0:
        ssig1, csig1 = 0.0, 1.0  # equatorial start: eq. 11 is indeterminate, take sigma_1 = 0
        somg1, comg1 = 0.0, 1.0
    else:
        ssig1, csig1 = _norm(sbet1, calp1 * cbet1)
        somg1, comg1 = _norm(salp0 * sbet1, calp1 * cbet1)
    k2 = WGS84_EP2 * calp0 * calp0  # eq. 9
    eps = k2 / (math.sqrt(1.0 + k2) + 1.0) ** 2  # eq. 16
    c1 = _c1(eps)
    # sigma_2 from s_2 = s_1 + s_12 (eqs. 7, 15, 20); the arc sigma_12 = sigma_2 - sigma_1 is formed
    # as tau_12 + B1'(tau_2) + B1(sigma_1), where tau = s / (b A1) = sigma + B1(sigma): the large
    # angles are never formed, only their sines and cosines by addition formulas
    b11 = _sin_series(ssig1, csig1, c1)
    sb, cb = math.sin(b11), math.cos(b11)
    stau1, ctau1 = ssig1 * cb + csig1 * sb, csig1 * cb - ssig1 * sb  # tau_1 = sigma_1 + B1(sigma_1)
    hi, lo = _b_a1(eps)  # tau_12 = s_12 / (b A1), a quotient by the double-double b A1 rounded once
    q = s12 / hi
    p, e = _two_prod(q, hi)
    tau12 = q + (((s12 - p) - e) - q * lo) / hi
    st, ct = math.sin(tau12), math.cos(tau12)
    stau2, ctau2 = stau1 * ct + ctau1 * st, ctau1 * ct - stau1 * st  # tau_2 = tau_1 + tau_12
    sig12 = tau12 + _sin_series(stau2, ctau2, _c1p(eps)) + b11  # eq. 20
    ss, cs = math.sin(sig12), math.cos(sig12)
    ssig2, csig2 = ssig1 * cs + csig1 * ss, csig1 * cs - ssig1 * ss
    # triangle NEB, eqs. 14, 13, 12
    salp2, calp2 = salp0, calp0 * csig2
    sbet2 = calp0 * ssig2
    cbet2 = max(_TINY, math.hypot(salp0, calp0 * csig2))
    somg2, comg2 = salp0 * ssig2, csig2
    omg12 = math.atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
    # longitude, eqs. 8, 23: lambda_12 = omega_12 - f sin(a0) [I3(sigma_2) - I3(sigma_1)]
    c3 = _c3(eps)
    lam12 = omg12 - _F * salp0 * _a3(eps) * (
        sig12 + (_sin_series(ssig2, csig2, c3) - _sin_series(ssig1, csig1, c3))
    )
    lat2 = math.degrees(math.atan2(sbet2, _F1 * cbet2))  # eq. 6
    lon2 = _normalize_lon_deg(lon1 + math.degrees(lam12))
    return lat2, lon2, math.degrees(math.atan2(salp2, calp2))


def _check(model: str, unit: str) -> None:
    if model not in ("sphere", "wgs84"):
        raise ValueError(f"model must be 'sphere' or 'wgs84', got {model!r}")
    if unit not in ("deg", "rad"):
        raise ValueError("Unit must be 'deg' or 'rad'.")


def _check_finite(v: float) -> None:
    """``ValueError`` for an infinite or NaN number of degrees."""
    if not math.isfinite(v):
        raise ValueError(f"decimal degrees must be finite, got {v}")


def _check_arguments(unit: str, **values: float) -> None:
    """``ValueError`` naming the argument for a NaN or infinite value, or a latitude (a name starting with ``lat``)
    beyond 90 degrees (pi / 2 radians) in magnitude."""
    limit = 90.0 if unit == "deg" else math.pi / 2.0
    for name, v in values.items():
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v}")
        if name.startswith("lat") and abs(v) > limit:
            raise ValueError(f"{name} must be within [-{limit:g}, {limit:g}] {unit}, got {v}")


def _check_radius(radius: float) -> float:
    """The sphere radius as a float; ``TypeError`` for a non-number, ``ValueError`` unless positive and finite."""
    radius = _real_scalar(radius, "radius")
    if not (radius > 0.0 and math.isfinite(radius)):
        raise ValueError(f"radius must be positive, got {radius:g}")
    return radius


def _coincident(lat: float, lon: float, lat0: float, lon0: float, unit: str) -> bool:
    """Whether two points are the same: equal latitudes and longitudes equal modulo 360 degrees, or both at one pole."""
    la, lo, la0, lo0 = (_degrees(x, unit) for x in (lat, lon, lat0, lon0))
    return la == la0 and (abs(la) == 90.0 or math.fmod(lo - lo0, 360.0) == 0.0)


def _radians(x: float, unit: str) -> float:
    return math.radians(x) if unit == "deg" else float(x)


def _degrees(x: float, unit: str) -> float:
    return math.degrees(x) if unit == "rad" else float(x)


def _normalize_lon_deg(lon: float) -> float:
    """Longitude in [-180, 180)."""
    lon = float(ssa_deg(lon))  # (-180, 180] by fmod
    return -180.0 if lon == 180.0 else lon  # the interval is closed at -180


def dms_to_decimal(degrees: ArrayLike, minutes: ArrayLike, seconds: ArrayLike = 0.0) -> Any:
    """Degrees, minutes, seconds to decimal degrees.

    Parameters
    ----------
    degrees : float or array_like, shape (N,)
        Degrees; its sign gives the sign of the result. A signed zero ``-0.0``
        counts as negative, so values in (-1, 0) round-trip.
    minutes : float or array_like, shape (N,)
        Minutes, a magnitude.
    seconds : float or array_like, shape (N,), optional
        Seconds, a magnitude.

    Returns
    -------
    float
        Decimal degrees.

    Raises
    ------
    TypeError
        If an argument is not a number.

    Examples
    --------
    >>> from more_transformations import geodesic
    >>> geodesic.dms_to_decimal(63, 25, 48)
    63.43
    >>> geodesic.dms_to_decimal(-0.0, 30)
    -0.5
    """
    def one(d: float, m: float, s: float) -> tuple[float]:
        sign = math.copysign(1.0, d)
        return (sign * (abs(d) + m / 60.0 + s / 3600.0),)  # 1 deg = 60 min = 3600 s

    return cast("float", map_scalars(one, degrees, minutes, seconds, n_out=1)[0])


def decimal_to_dms(value: ArrayLike) -> tuple[Any, Any, Any]:
    """Decimal degrees to degrees, minutes, seconds.

    Parameters
    ----------
    value : float or array_like, shape (N,)
        Decimal degrees.

    Returns
    -------
    degrees, minutes, seconds : float, int, float or numpy.ndarray, shape (N,)
        The sign is carried by the degrees, as a signed float (``-0.5`` gives
        degrees ``-0.0``); minutes and seconds are magnitudes. The minutes are
        taken with ``int()`` and the seconds are what is left, so a fraction of 59.99999999 minutes gives
        59 minutes and 59.9999 seconds, never 60 minutes and 0 seconds: a value that rounds to
        the next minute is not carried into it.

    Raises
    ------
    ValueError
        If ``value`` is infinite or NaN.
    TypeError
        If ``value`` is not a number.

    Examples
    --------
    >>> from more_transformations import geodesic
    >>> geodesic.decimal_to_dms(-63.5)
    (-63.0, 30, 0.0)
    """
    def one(v: float) -> tuple[float, int, float]:
        _check_finite(v)
        mag = abs(v)
        degrees = float(int(mag))
        rem_min = (mag - degrees) * 60.0  # 1 deg = 60 min
        minutes = int(rem_min)
        seconds = (rem_min - minutes) * 60.0  # 1 min = 60 s
        return math.copysign(degrees, v), minutes, seconds

    return map_scalars(one, value, n_out=3, dtypes=(float, int, float))


def decimal_to_dm(value: ArrayLike) -> tuple[Any, Any]:
    """Decimal degrees to degrees and decimal minutes.

    Parameters
    ----------
    value : float or array_like, shape (N,)
        Decimal degrees.

    Returns
    -------
    degrees, minutes : float or numpy.ndarray, shape (N,)
        The sign is carried by the degrees, as a signed float; minutes are a
        magnitude.

    Raises
    ------
    ValueError
        If ``value`` is infinite or NaN.
    TypeError
        If ``value`` is not a number.

    Examples
    --------
    >>> from more_transformations import geodesic
    >>> geodesic.decimal_to_dm(63.5)
    (63.0, 30.0)
    """
    def one(v: float) -> tuple[float, float]:
        _check_finite(v)
        mag = abs(v)
        degrees = float(int(mag))
        minutes = (mag - degrees) * 60.0  # 1 deg = 60 min
        return math.copysign(degrees, v), minutes

    return map_scalars(one, value, n_out=2)


def _distance_and_bearing(
    lat: float, lon: float, lat0: float, lon0: float, model: str, radius: float, unit: str
) -> tuple[float, float]:
    """Distance [m] and initial bearing [rad, 0 to 2 pi) from the reference to the point."""
    if _coincident(lat, lon, lat0, lon0, unit):
        return 0.0, 0.0  # the bearing of a point on itself is 0 by convention
    if model == "sphere":
        phi1, lam1 = _radians(lat0, unit), _radians(lon0, unit)
        phi2, lam2 = _radians(lat, unit), _radians(lon, unit)
        dphi = phi2 - phi1  # (Snyder 1987, eq. 5-3a, p. 30)
        dlam = lam2 - lam1  # (Snyder 1987, eqs. 5-3a, 5-4b, p. 30)

        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2  # (eq. 5-3a)
        a = min(1.0, max(0.0, a))  # keeps sqrt(a), sqrt(1 - a) real under round-off
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))  # (eq. 5-3a, atan2 form)
        d = radius * c  # arc length on the sphere, d = R c

        y = math.sin(dlam) * math.cos(phi2)  # numerator of (eq. 5-4b)
        x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)  # denominator
        theta = math.atan2(y, x)  # (eq. 5-4b, quadrant by atan2)
        return d, float(wrap_0_2pi(theta))

    dist_m, fwd_az_deg, _ = _inverse_wgs84(
        _degrees(lat0, unit), _degrees(lon0, unit), _degrees(lat, unit), _degrees(lon, unit)
    )
    return float(dist_m), math.radians(float(wrap_0_360(fwd_az_deg)))


def _destination(
    lat0: float,
    lon0: float,
    bearing_rad: float,
    distance: float,
    model: str,
    radius: float,
    unit: str,
) -> tuple[float, float]:
    """Destination [deg, deg] from a reference in ``unit`` and a bearing in radians."""
    if model == "sphere":
        phi1 = _radians(lat0, unit)
        lam1 = _radians(lon0, unit)
        delta = distance / radius  # arc angle c = d / R of (Snyder 1987, eqs. 5-5, 5-6, p. 31)
        theta = bearing_rad

        sin_phi2 = math.sin(phi1) * math.cos(delta) + math.cos(phi1) * math.sin(delta) * math.cos(theta)  # (eq. 5-5)
        sin_phi2 = min(1.0, max(-1.0, sin_phi2))  # keeps the asin argument in [-1, 1] under round-off
        phi2 = math.asin(sin_phi2)  # (eq. 5-5)

        # (eq. 5-6), numerator and denominator multiplied by cos phi1 > 0, eq. 5-5 substituted
        y = math.sin(theta) * math.sin(delta) * math.cos(phi1)
        x = math.cos(delta) - math.sin(phi1) * sin_phi2
        lam2 = lam1 + math.atan2(y, x)  # (eq. 5-6, quadrant by atan2)

        return math.degrees(phi2), _normalize_lon_deg(math.degrees(lam2))

    lat2, lon2, _ = _direct_wgs84(
        _degrees(lat0, unit), _degrees(lon0, unit), math.degrees(float(wrap_0_2pi(bearing_rad))), distance
    )
    return float(lat2), float(_normalize_lon_deg(lon2))


def bearing_and_range(
    lat: ArrayLike,
    lon: ArrayLike,
    lat0: ArrayLike,
    lon0: ArrayLike,
    *,
    model: str = "sphere",
    radius: float = EARTH_RADIUS_M,
    unit: str = "deg",
    wrap: str = "signed",
) -> tuple[Any, Any]:
    """Initial bearing and distance from a reference to a point.

    Parameters
    ----------
    lat, lon : float or array_like, shape (N,)
        The point, in ``unit``.
    lat0, lon0 : float or array_like, shape (N,)
        The reference, in ``unit``.
    model : {"sphere", "wgs84"}, optional
        ``"sphere"``: great-circle distance (haversine) and spherical initial
        bearing. ``"wgs84"``: the shortest geodesic on the WGS-84 ellipsoid
        (Karney 2013).
    radius : float, optional
        Sphere radius [m]; used only for ``model="sphere"``.
    unit : {"deg", "rad"}, optional
        Unit of the latitudes and longitudes and of the returned bearing.
    wrap : {"signed", "positive"}, optional
        ``"signed"`` gives the bearing in ``(-180, 180]`` degrees or ``(-pi, pi]`` radians,
        ``"positive"`` the same direction in ``[0, 360)`` degrees or ``[0, 2 pi)`` radians.

    Returns
    -------
    bearing, range : float or numpy.ndarray, shape (N,)
        Initial bearing at the reference, clockwise from north, in
        ``(-180, 180]`` degrees or ``(-pi, pi]`` radians (``wrap="signed"``) or
        ``[0, 360)`` degrees or ``[0, 2 pi)`` radians, and the distance
        [m].

    Raises
    ------
    ValueError
        If ``model``, ``unit`` or ``wrap`` is invalid, or ``radius`` is not positive (``model="sphere"``),
        or a latitude, longitude, bearing or distance is NaN or infinite, or a latitude is beyond 90 degrees
        in magnitude (the error names the argument; one refused element refuses the call).
    TypeError
        If an argument is not a number.

    Notes
    -----
    ``model="wgs84"`` solves the inverse geodesic problem: the geodesic is mapped on an auxiliary
    sphere (eqs. 5-14 of [2]_), its length and the longitude difference are Fourier series of the
    arc in the expansion parameter to the sixth order (eqs. 7, 8, 15-26), and the azimuth at the
    reference is found by Newton's method from the starting values of eqs. 48-57. The distance is
    accurate to about 10 nm and the bearing to a few nano-degrees; for a nearly antipodal pair the
    bearing is only determined to the square root of the round-off. Two points are coincident
    when their latitudes are equal and their longitudes are equal modulo 360 degrees, or when both
    are at the same pole whatever their longitudes; the bearing and the range of coincident points
    are both 0, for both models.

    References
    ----------
    .. [1] Snyder (1987), eqs. 5-3a and 5-4b, p. 30.
    .. [2] Karney, C. F. F. (2013). Algorithms for geodesics. *Journal of Geodesy*, 87, 43-55,
       eqs. 5-26 and 44-57.

    Examples
    --------
    >>> from more_transformations import geodesic
    >>> b, d = geodesic.bearing_and_range(1.0, 0.0, 0.0, 0.0)
    >>> round(b, 6), round(d)
    (0.0, 111195)
    """
    _check(model, unit)
    _check_wrap(wrap)
    radius = _check_radius(radius) if model == "sphere" else radius

    def one(la: float, lo: float, la0: float, lo0: float) -> tuple[float, float]:
        _check_arguments(unit, lat=la, lon=lo, lat0=la0, lon0=lo0)
        d, bearing = _distance_and_bearing(la, lo, la0, lo0, model, radius, unit)
        if unit == "deg":
            bearing = float(wrap_0_360(math.degrees(bearing)))
        if wrap == "signed":
            bearing = float(ssa_deg(bearing) if unit == "deg" else ssa(bearing))
        return bearing, d

    return map_scalars(one, lat, lon, lat0, lon0, n_out=2)


def destination(
    lat0: ArrayLike,
    lon0: ArrayLike,
    bearing: ArrayLike,
    distance: ArrayLike,
    *,
    model: str = "sphere",
    radius: float = EARTH_RADIUS_M,
    unit: str = "deg",
) -> tuple[Any, Any]:
    """Destination point from a reference, an initial bearing and a distance.

    Parameters
    ----------
    lat0, lon0 : float or array_like, shape (N,)
        The reference, in ``unit``.
    bearing : float or array_like, shape (N,)
        Initial bearing, clockwise from north, in ``unit``.
    distance : float or array_like, shape (N,)
        Distance along the geodesic [m].
    model : {"sphere", "wgs84"}, optional
        ``"sphere"``: spherical direct problem. ``"wgs84"``: the geodesic on the
        WGS-84 ellipsoid (Karney 2013).
    radius : float, optional
        Sphere radius [m]; used only for ``model="sphere"``.
    unit : {"deg", "rad"}, optional
        Unit of the latitudes, longitudes and the bearing.

    Returns
    -------
    lat, lon : float or numpy.ndarray, shape (N,)
        The destination, in ``unit``; ``lon`` in ``[-180, 180)`` degrees or
        ``[-pi, pi)`` radians.

    Raises
    ------
    ValueError
        If ``model`` or ``unit`` is invalid, or ``radius`` is not positive (``model="sphere"``),
        or a latitude, longitude, bearing or distance is NaN or infinite, or ``lat0`` is beyond 90 degrees
        in magnitude (the error names the argument; one refused element refuses the call).
    TypeError
        If an argument is not a number.

    Notes
    -----
    ``model="wgs84"`` solves the direct geodesic problem: the arc of the auxiliary sphere that
    belongs to the distance is found by Helmert's inversion of the distance series (eqs. 7, 15, 20
    of [2]_), the end point on the sphere gives the latitude (eqs. 13, 6) and the longitude follows
    from eq. 8. A negative distance runs the geodesic backwards. The position is accurate to about
    10 nm.

    References
    ----------
    .. [1] Snyder (1987), eqs. 5-5 and 5-6, p. 31.
    .. [2] Karney, C. F. F. (2013). Algorithms for geodesics. *Journal of Geodesy*, 87, 43-55,
       eqs. 5-26.

    Examples
    --------
    >>> from more_transformations import geodesic
    >>> lat, lon = geodesic.destination(0.0, 0.0, 90.0, 111194.93)
    >>> round(lat, 6), round(lon, 4)
    (0.0, 1.0)
    """
    _check(model, unit)
    radius = _check_radius(radius) if model == "sphere" else radius

    def one(la0: float, lo0: float, brg: float, dist: float) -> tuple[float, float]:
        _check_arguments(unit, lat0=la0, lon0=lo0, bearing=brg, distance=dist)
        lat2, lon2 = _destination(la0, lo0, _radians(brg, unit), dist, model, radius, unit)
        if unit == "rad":
            return math.radians(lat2), math.radians(lon2)
        return lat2, lon2

    return map_scalars(one, lat0, lon0, bearing, distance, n_out=2)


class Geodesic:
    """Namespace of the functions of `more_transformations.geodesic`."""

    bearing_and_range = staticmethod(bearing_and_range)
    destination = staticmethod(destination)
    dms_to_decimal = staticmethod(dms_to_decimal)
    decimal_to_dms = staticmethod(decimal_to_dms)
    decimal_to_dm = staticmethod(decimal_to_dm)
