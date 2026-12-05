"""Compile-ready plain forms of the angle wrap and the course of a vector of ``angles``.

Module-level functions of floats, returning a float or a fixed-size tuple,
written only in the arithmetic ``numba.njit`` accepts (``numpy`` scalar
functions, no keyword-only arguments, no Python objects). They are the one
implementation: ``angles.ssa``, ``wrap_0_2pi`` and ``unwrap`` call them, so the
numpy functions and these functions give the same bits.

Equations (keys in References):

* ``ssa(x) = x - T k`` with ``T = 2 pi``, the smallest signed angle, in
  ``(-pi, pi]``: pi included, -pi not, so half a turn is +pi in both
  directions. It is evaluated as ``fmod(x, T)`` followed by one period of correction (no
  source equation; a software form of the definition, see ``ssa``), as are
  ``ssa_deg`` (``T = 360``), ``wrap_0_2pi`` and ``wrap_0_360`` (``[0, T)``).
* ``roll_of(y, z) = ssa(atan2(z, y))``, the angle about x of a direction in
  the (y, z) plane: the inverse of ``Rx`` restricted to that plane,
  ``[[c, -s], [s, c]]`` (Fossen 2011, eq. 2.15, p. 22).

Every function also takes NumPy arrays in a plain Python call (the
arithmetic is elementwise); under ``numba.njit`` it is typed for the scalars
it is called with.

References
----------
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
@compile_ready
def ssa(angle: Real) -> Real:
    """
    Smallest signed angle in ``(-pi, pi]`` (radians): ``ssa(pi) = pi``,
    ``ssa(-pi) = pi``. The interval is closed at pi, open at -pi.

    The angle is reduced first and moved by one period afterwards,
    ``r = fmod(x, T)``, ``r += T`` if ``r <= -T/2``, ``r -= T`` if
    ``r > T/2``, ``T = 2 pi`` as a binary64 number and ``T/2`` the binary64
    ``pi``. ``fmod`` is exact, so ``r`` is ``x`` modulo the represented period
    ``T`` with no rounding of ``x`` before the reduction (an expression
    ``pi - (pi - x) mod T`` rounds ``pi - x`` first and loses the remainder of
    a large angle or the side of a boundary neighbour of ``pi``). The map is the
    modulo of the *represented* period: ``T`` is the double nearest ``2 pi``, so
    for ``|x|`` beyond about ``1e8`` the result differs from a reduction by the
    true ``2 pi`` (that needs a multiword ``pi``; it is not done here). An
    angle already in ``(-pi, pi]`` is returned unchanged, tiny angles and the
    sign of zero included; ``nan`` and ``inf`` give ``nan``.
    """
    r = np.fmod(angle, 2.0 * np.pi)
    # r - (0.0 - m T) = r + m T, but r - (+0.0) keeps r = -0.0 (r + 0.0 would give +0.0)
    r = r - (0.0 - (r <= -np.pi) * (2.0 * np.pi))  # r in (-T, -T/2] -> (0, T/2]
    return r - (r > np.pi) * (2.0 * np.pi)  # r in (T/2, T) -> (-T/2, 0)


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
    Angle in ``[0, 2 pi)`` (radians): ``r = fmod(x, T)``, ``T = 2 pi`` as a
    binary64 number, plus ``T`` for a negative remainder (the modulo of the
    represented period, see ``ssa``). The result is never ``T`` itself: for a
    tiny negative angle ``r + T`` rounds to ``T``, and 0 is returned, the point
    of the range nearest the exact result ``T - |x|`` on the circle (distance
    ``|x|``, against about one ulp of ``T`` for the largest double below ``T``);
    ``wrap_0_2pi(-1e-20)`` is ``0.0``. A tiny positive angle and zero are unchanged (``-0.0`` gives
    ``+0.0``). ``nan`` and ``inf`` give ``nan``.
    """
    period = 2.0 * np.pi
    r = np.fmod(angle, period)
    r = r + (r < 0.0) * period
    return (r + 0.0) * (r < period)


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
