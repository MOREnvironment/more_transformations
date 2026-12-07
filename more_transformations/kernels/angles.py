"""Compile-ready plain forms of the angle wrap and the course of a vector of ``angles``.

Module-level functions of floats, returning a float or a fixed-size tuple,
written only in the arithmetic ``numba.njit`` accepts (``numpy`` scalar
functions, no keyword-only arguments, no Python objects). They are the one
implementation: ``angles.ssa``, ``wrap_0_2pi`` and ``unwrap`` call them, so the
numpy functions and these functions give the same bits.

Equations (keys in References):

* ``ssa(x) = x - 2 pi k``, the smallest signed angle, in ``(-pi, pi]``: pi
  included, -pi not, so half a turn is +pi in both directions. In radians it
  is evaluated as the reduction by the true ``2 pi`` in parts (Cody and Waite
  1980): ``fmod`` by the binary64 ``2 pi`` (exact), then the period's low
  part ``2 pi - fl(2 pi)`` (``2.449e-16``, carried in three parts) subtracted
  with the rounding errors kept, and one rounding at the end; so the result
  is the binary64 value nearest the exact ``x - 2 pi k`` (see ``ssa``).
  ``wrap_0_2pi`` (``[0, 2 pi)``) is reduced the same way. ``ssa_deg`` and
  ``wrap_0_360`` reduce by the exact binary64 period 360 with ``fmod``.
* ``roll_of(y, z) = ssa(atan2(z, y))``, the angle about x of a direction in
  the (y, z) plane: the inverse of ``Rx`` restricted to that plane,
  ``[[c, -s], [s, c]]`` (Fossen 2011, eq. 2.15, p. 22).

Every function also takes NumPy arrays in a plain Python call (the
arithmetic is elementwise); under ``numba.njit`` it is typed for the scalars
it is called with.

``ssa`` and ``wrap_0_2pi`` rely on the order of their floating-point
operations (error-free sums): compile them with ``numba.njit`` as is, not with
``fastmath=True``, which reassociates the sums and loses the low part.

References
----------
- Cody, W. J. and Waite, W. (1980). *Software Manual for the Elementary
  Functions*. Prentice-Hall, Englewood Cliffs. Ch. 8 (argument reduction by a
  constant split into parts).
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, Property 2.1, p. 20;
  eq. 2.15, p. 22.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from more_transformations.kernels._compile_ready import compile_ready

if TYPE_CHECKING:
    from more_transformations.kernels._compile_ready import Real


# ----------------------------------------------------------------------
# Angle wrap
# ----------------------------------------------------------------------
# The true period 2 pi in parts (Cody and Waite 1980): 2 pi = _T_HI + _L1 + _L2 + _L3 to 2e-49.
# _T_HI is the binary64 2 pi (2.449e-16 below 2 pi); _L1 and _L2 have 26 significant bits each, so
# n _L1 and n _L2 are exact for |n| < 2^27; _L3 is the rest, rounded to binary64. The values are
# 2 pi - fl(2 pi) split at 26 bits, computed with 300-bit arithmetic (mpmath).
_T_HI = 2.0 * np.pi
_L1 = 2.4492935728214377e-16
_L2 = 2.5473268713939197e-24
_L3 = -5.989539619436679e-33
# 2 pi - fl(2 pi) rounded to binary64, 2.4492935982947064e-16: the range decisions
_T_LO = _L1 + _L2
_PI_HI = np.pi  # the binary64 pi; the true pi is _PI_HI + _T_LO / 2 (to 1e-32)
# 2^27: below it in whole periods, n _L1 and n _L2 are exact and the low part is applied
_Q_EXACT = 134217728.0
# the spacing of binary64 at pi: -_PI_HI + _U_PI is the least binary64 above -_PI_HI
_U_PI = 4.440892098500626e-16
# The range (-pi, pi] holds the binary64 numbers above -_PI_HI up to _PI_HI: the binary64 -pi is out
# (the convention that half a turn is +pi). An exact value -_PI_HI + d rounds to -_PI_HI; the point
# of the range nearest it on the circle is _PI_HI (at 2 (pi - _PI_HI) + d) when d < (_U_PI - 2 (pi -
# _PI_HI)) / 2, else -_PI_HI + _U_PI.
_MINUS_PI_SPLIT = 9.957992501029599e-17


@compile_ready
def ssa(angle: Real) -> Real:
    """
    Smallest signed angle in ``(-pi, pi]`` (radians): ``ssa(pi) = pi``,
    ``ssa(-pi) = pi``. The interval is closed at pi, open at -pi.

    The result is the binary64 number nearest the exact ``x - 2 pi k`` with
    the true ``2 pi``, for ``|x|`` below ``2^27 fl(2 pi)`` (``8.4e8`` rad). The
    binary64 ``2 pi``, ``T = fl(2 pi)``, is ``2.449e-16`` below ``2 pi``: a
    reduction by ``T`` alone is off by that much per period, more than half
    an ulp for every result of magnitude below ``4`` (every ``ssa`` result)
    (``ssa(3.529911371762259)`` was 0.55 ulp off, ``ssa(2 pi + 1e-10)`` about
    ``2e10`` ulps, as the ulp at ``1e-10`` is ``1.3e-26``). So the
    reduction is done in parts (Cody and Waite 1980): ``r = fmod(x, T)`` is
    exact, ``x = q T + r``; a whole ``T`` is added or taken away (exact) when
    the exact value ``r - q (2 pi - T)`` is at or below ``-pi`` or above
    ``pi``, comparing with the true pi; then ``n (2 pi - T)``, ``n`` the
    periods removed, is subtracted with ``2 pi - T`` in three parts and the
    rounding of the first subtraction kept (an error-free two-sum), and the
    sum is rounded once. Checked against 200-bit values (mpmath) on 365 260
    inputs: in range, one and many periods out, up to ``8.4e8``, near every
    ``k pi`` and ``k 2 pi`` (``k`` up to ``2^27``), and their binary64
    neighbours.

    An angle already in ``(-pi, pi]`` is returned unchanged (``n = 0``), tiny
    angles and the sign of zero included. The range holds the binary64
    numbers above ``-fl(pi)`` up to ``fl(pi)``: the binary64 ``-pi`` is out
    (half a turn is ``+pi``), and ``ssa(-fl(pi))`` is ``fl(pi)``. An exact
    result that rounds to ``-fl(pi)`` gives the point of the range nearest it
    on the circle, ``fl(pi)`` or the least binary64 above ``-fl(pi)``
    (``ssa(nextafter(pi, 4))`` is ``-3.1415926535897927``). For
    ``|x| >= 8.4e8`` the true reduction would need ``2 pi`` to more digits
    than kept here, and the result is the reduction by the binary64 period
    ``T`` alone (as before 1.1.2). ``nan`` and ``inf`` give ``nan``.
    """
    r = np.fmod(angle, _T_HI)  # exact: angle = q _T_HI + r
    q = np.rint((angle - r) / _T_HI)  # the whole periods removed, an integer
    small = np.abs(q) < _Q_EXACT  # the low part is applied (below 8.4e8 rad)
    qs = q * small
    lo = 0.5 * small * _T_LO  # pi = _PI_HI + lo, or the binary64 pi alone for a large angle
    # c = +1 when the exact value r - q (2 pi - T) is at or below -pi, -1 when it is above pi
    c = ((r + _PI_HI) <= qs * _T_LO - lo) * 1.0 - ((r - _PI_HI) > qs * _T_LO + lo) * 1.0
    # r + c T, exact (Sterbenz); r - (+0.0) keeps r = -0.0 (r + 0.0 would give +0.0)
    r = r - (0.0 - c * _T_HI)
    # the whole periods removed; 0 for an angle in (-pi, pi], so v below is r = x. The + 0.0 makes
    # n = +0.0 where it would be -0.0 (a negative large angle), which would turn r = -0.0 into +0.0
    n = (q - c) * small + 0.0
    p1 = n * _L1  # exact
    s = r - p1  # error-free two-sum: s + e = r - p1 exactly
    b = s - r
    e = (r - (s - b)) - (p1 + b)
    p2 = n * _L2  # exact
    s2 = s - p2  # error-free two-sum: s2 + e2 = s - p2 exactly
    b2 = s2 - s
    e2 = (s - (s2 - b2)) - (p2 + b2)
    # what is left, n _L3 - e - e2, is far below the ulp of the result; its own rounding (about
    # 2^-53 of it) is below 1e-40. The + 0.0: _L3 < 0 makes 0 * _L3 = -0.0, and v = -0.0 - (-0.0)
    # would be +0.0
    tail = ((n * _L3 - e) - e2) + 0.0
    v = s2 - tail  # one rounding of r - n (_L1 + _L2 + _L3)
    # v = -_PI_HI is out of the range: the nearest point of the range on the circle, from v's
    # rounding error d (the exact value is v + d; d = 0 for the input -_PI_HI itself, which gives
    # pi)
    d = (s2 - v) - tail
    at = (v == -_PI_HI) * 1.0
    to_pi = at * (d < _MINUS_PI_SPLIT)
    return v - (0.0 - (to_pi * _T_HI + (at - to_pi) * _U_PI))  # v - (+0.0) keeps v = -0.0


@compile_ready
def ssa_deg(angle: Real) -> Real:
    """
    The degree form of ``ssa``: ``fmod(x, 360)``, plus 360 if the remainder is
    ``<= -180``, minus 360 if it is ``> 180``, in ``(-180, 180]``,
    ``ssa_deg(-180) = 180``. Degrees. The periods 180 and 360 are exact binary64
    numbers, so the reduction is the exact modulo for every finite ``x``; an
    angle already in ``(-180, 180]`` is returned unchanged.
    """
    r = np.fmod(angle, 360.0)
    r = r - (0.0 - (r <= -180.0) * 360.0)  # as in ssa: keeps r = -0.0
    return r - (r > 180.0) * 360.0


@compile_ready
def wrap_0_2pi(angle: Real) -> Real:
    """
    Angle in ``[0, 2 pi)`` (radians): the binary64 number nearest the exact
    ``x - 2 pi k`` with the true ``2 pi``, reduced in parts as in ``ssa``
    (``|x|`` below ``8.4e8`` rad; beyond, the reduction by the binary64 period
    alone, as before 1.1.2). ``r = fmod(x, T)``, ``T = fl(2 pi)``; when the
    exact value is negative, ``T`` is added with its rounding error kept (an
    error-free two-sum). The binary64 ``2 pi`` is below ``2 pi`` and so in
    the range: ``wrap_0_2pi(fl(2 pi))`` is ``fl(2 pi)``. An exact value
    between ``fl(2 pi)`` and ``2 pi`` that lies nearer ``2 pi`` (the same
    point as 0 on the circle) than ``fl(2 pi)`` gives 0, the point of the
    range nearest it on the circle: ``wrap_0_2pi(-1e-20)`` is ``0.0``. A tiny
    positive angle and zero are unchanged (``-0.0`` gives ``+0.0``). ``nan``
    and ``inf`` give ``nan``.
    """
    r = np.fmod(angle, _T_HI)  # exact: angle = q _T_HI + r
    q = np.rint((angle - r) / _T_HI)
    small = np.abs(q) < _Q_EXACT
    qs = q * small
    c = (r < qs * _T_LO) * 1.0  # the exact value r - q (2 pi - T) is negative: one period more
    a = c * _T_HI
    # error-free two-sum: s0 + e0 = a + r exactly (|a| >= |r| when c = 1; e0 = 0 when c = 0)
    s0 = a + r
    e0 = r - (s0 - a)
    n = (qs - c) * small
    p1 = n * _L1  # exact
    s1 = s0 - p1  # error-free two-sum: s1 + e1 = s0 - p1 exactly
    b = s1 - s0
    e1 = (s0 - (s1 - b)) - (p1 + b)
    p2 = n * _L2  # exact
    s = s1 - p2  # error-free two-sum: s + e2 = s1 - p2 exactly
    b2 = s - s1
    e2 = (s1 - (s - b2)) - (p2 + b2)
    tail = ((n * _L3 - e1) - e0) - e2
    v = s - tail  # one rounding of the exact value
    # nearer 2 pi (= 0 on the circle) than fl(2 pi): the exact value is above fl(2 pi) + (2 pi -
    # fl(2 pi)) / 2; for a large angle (the binary64 period alone) the sum that rounds to the period
    # itself
    near_two_pi = (((s - _T_HI) - tail) > 0.5 * _T_LO) * small + (s0 >= _T_HI) * (1.0 - small)
    return (v + 0.0) * (1.0 - near_two_pi)


@compile_ready
def wrap_0_360(angle: Real) -> Real:
    """The degree form of ``wrap_0_2pi``, ``[0, 360)``: ``fmod(x, 360)``, plus 360
    for a negative remainder; a tiny negative angle, where the sum rounds to
    360, returns 0 (``wrap_0_360(-1e-20)`` is ``0.0``); never 360."""
    r = np.fmod(angle, 360.0)
    r = r + (r < 0.0) * 360.0
    return (r + 0.0) * (r < 360.0)


# ----------------------------------------------------------------------
# Course / bearing of a planar vector (inverse of course_tangent)
# ----------------------------------------------------------------------
@compile_ready
def course_of(n: Real, e: Real) -> Real:
    """
    Course (bearing) of the planar vector with north component ``n`` and east
    component ``e``, clockwise from north: ``ssa(atan2(e, n))``, in
    ``(-pi, pi]``. The inverse of ``course_tangent``:
    ``course_tangent(course_of(n, e))`` is ``(n, e) / sqrt(n^2 + e^2)``.
    Course from north is the angle from the x_n axis (Fossen 2011,
    Definition 2.4, p. 39, as ``ecef.bearing_and_range``). The
    ``ssa`` turns ``atan2(-0.0, -1) = -pi`` into ``pi``. For an ENU vector
    pass ``n = v[1]``, ``e = v[0]``. Zero vector (both components zero, of
    either sign): the direction is undefined and 0 is returned (a convention;
    atan2 alone would give pi for ``n = -0.0``).
    """
    nonzero = (n != 0.0) | (e != 0.0)  # -0.0 compares equal to 0.0
    return ssa(np.arctan2(e, n)) * nonzero  # (Fossen 2011, Def. 2.4: angle from x_n); ssa: (-pi, pi]


@compile_ready
def roll_of(y: Real, z: Real) -> Real:
    """
    Angle about the x axis of the vector ``(y, z)`` in the plane normal to x,
    ``gamma = ssa(atan2(z, y))`` [rad], in ``(-pi, pi]``: the rotation about x
    that takes the y axis onto the direction of ``(y, z)``. The inverse of the
    rotation about x of ``Rx_planar_entries``, as ``course_of`` is the inverse
    of ``course_tangent``: ``Rx_planar_entries(gamma)`` applied to ``(1, 0)``
    gives ``(cos gamma, sin gamma) = (y, z) / sqrt(y^2 + z^2)``.

    Derivation. ``Rx(gamma)`` restricted to the (y, z) plane is ``[[c, -s],
    [s, c]]`` (Fossen 2011, eq. 2.15, p. 22), so it takes ``(1, 0)`` to
    ``(c, s)``; ``(y, z) = r (c, s)`` with ``r >= 0`` gives ``gamma =
    atan2(z, y)``. The ``ssa`` turns ``atan2(-0.0, y < 0) = -pi`` into ``pi``.
    Zero vector (both components zero, of either sign): the direction is
    undefined and 0 is returned (a convention, as in ``course_of``).
    """
    nonzero = (y != 0.0) | (z != 0.0)  # -0.0 compares equal to 0.0
    return ssa(np.arctan2(z, y)) * nonzero  # (Fossen 2011, eq. 2.15, p. 22, inverted); ssa: (-pi, pi]


@compile_ready
def bearing_range(dn: Real, de: Real) -> tuple[Real, Real]:
    """
    ``(course_of(dn, de), hypot(dn, de))``: bearing (rad, clockwise from
    north, ``(-pi, pi]``) and horizontal range of a planar offset
    ``(dn, de)`` between two points in NED metres. The planar counterpart of
    ``ecef.bearing_and_range`` (latitude/longitude); Euclidean
    norm without overflow or underflow of the squares, no new source.
    """
    return course_of(dn, de), np.hypot(dn, de)
