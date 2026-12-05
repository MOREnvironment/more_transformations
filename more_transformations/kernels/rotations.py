"""Compile-ready plain forms of the planar rotations, the skew matrix and the rotation-vector
exponential and logarithm of ``rotations``.

Module-level functions of floats, returning a float or a fixed-size tuple,
written only in the arithmetic ``numba.njit`` accepts (``numpy`` scalar
functions, no keyword-only arguments, no Python objects). They are the one
implementation of the planar rotations: ``rotations.Rx``, ``Ry`` and ``Rz`` call
them, so the numpy functions and these functions give the same bits.

Equations (keys in References):

* ``Rz(chi)`` restricted to the north-east plane, ``[[c, -s], [s, c]]``,
  ``c = cos chi``, ``s = sin chi`` (Fossen 2011, eq. 2.15, p. 22). Its first
  column ``(c, s)`` is the unit tangent of a course ``chi`` (clockwise from
  north, seen from above, z down); its second column ``(-s, c)`` is the unit
  normal to starboard (right) of that course, ``(s, -c)`` the normal to port
  (left). ``planar_rotate`` applies it (path frame -> north-east),
  ``planar_rotate_T`` its transpose (north-east -> path frame: along-track,
  cross-track to starboard). Columns and transpose of eq. 2.15, no new source.
* ``S(v) = [[0, -v3, v2], [v3, 0, -v1], [-v2, v1, 0]]``, ``S(v) a = v x a``
  (Fossen 2011, eq. 2.10, p. 20), ``v`` and ``a`` in one frame, the result
  in that frame. ``rotations.skew`` gives the same bits.
* The exponential ``Exp(phi)`` of a rotation vector (Rodrigues, Fossen 2011,
  eq. 2.12, p. 21) and its logarithm through the unit quaternion (Fossen
  2011, Algorithm 2.2, p. 32; Sola 2017, eqs. 105-106, p. 23). ``phi`` is
  in the frame of the axes it turns about: ``R_hat Exp(rho_b)`` is a turn
  about BODY axes, ``rho_b`` in BODY. These use the ``math`` functions of
  floats and take scalars only (they branch); ``rotations.from_rotation_vector``
  and ``to_rotation_vector`` keep their own vectorised form, held to these
  to rounding by the tests.

The planar functions also take NumPy arrays in a plain Python call (the
arithmetic is elementwise); under ``numba.njit`` every function is typed for
the scalars it is called with.

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, eq. 2.10, p. 20;
  eq. 2.12, p. 21; eq. 2.15, p. 22; Algorithm 2.2, p. 32.
- Sola, J. (2017). Quaternion kinematics for the error-state Kalman filter.
  arXiv:1711.02508. Eqs. 105-106, p. 23.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from more_transformations.kernels._compile_ready import compile_ready
from more_transformations.kernels.euler import _fill3x3
from more_transformations.kernels.quaternion import q_from_R, q_to_rotation_vector

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from more_transformations.kernels._compile_ready import Real


# ----------------------------------------------------------------------
# Planar rotation by a course angle (north-east plane)
# ----------------------------------------------------------------------
@compile_ready
def Rz_planar_entries(angle: Real) -> tuple[Real, Real, Real, Real]:
    """
    ``Rz(angle)`` restricted to the north-east plane, ``[[c, -s], [s, c]]``,
    as ``(c, -s, s, c)`` row-major, ``c = cos(angle)``, ``s = sin(angle)``
    (Fossen 2011, eq. 2.15, p. 22). Radians; ``angle`` clockwise from north
    seen from above (positive about the NED z axis, down).
    """
    c, s = np.cos(angle), np.sin(angle)
    return c, -s, s, c  # (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def Rx_planar_entries(angle: Real) -> tuple[Real, Real, Real, Real]:
    """
    The non-trivial 2x2 block of ``Rx(angle)`` (rows and columns y, z),
    ``[[c, -s], [s, c]]``, as ``(c, -s, s, c)`` row-major (Fossen 2011,
    eq. 2.15, p. 22). Radians. Used by ``rotations.Rx``.
    """
    c, s = np.cos(angle), np.sin(angle)
    return c, -s, s, c  # (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def Ry_planar_entries(angle: Real) -> tuple[Real, Real, Real, Real]:
    """
    The non-trivial 2x2 block of ``Ry(angle)`` (rows and columns x, z),
    ``[[c, s], [-s, c]]``, as ``(c, s, -s, c)`` row-major (Fossen 2011,
    eq. 2.15, p. 22). Radians. Used by ``rotations.Ry``.
    """
    c, s = np.cos(angle), np.sin(angle)
    return c, s, -s, c  # (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def planar_rotate(angle: Real, a: Real, b: Real) -> tuple[Real, Real]:
    """
    ``(n, e) = Rz2(angle) (a, b)``: a planar vector given along (``a``) and to
    starboard of (``b``) a course ``angle`` (radians, clockwise from north), in
    north-east components. Rz of Fossen 2011, eq. 2.15, p. 22, upper-left
    block.
    """
    r11, r12, r21, r22 = Rz_planar_entries(angle)
    return r11 * a + r12 * b, r21 * a + r22 * b  # (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def planar_rotate_T(angle: Real, n: Real, e: Real) -> tuple[Real, Real]:
    """
    ``(a, b) = Rz2(angle)^T (n, e)``: a north-east vector in the frame of a
    course ``angle`` (radians, clockwise from north): ``a`` along the course,
    ``b`` to starboard of it. Applied to ``p - p0`` it gives the along-track
    and the cross-track distance (positive to starboard) of ``p`` from a line
    through ``p0``. Transpose of Rz of Fossen 2011, eq. 2.15, p. 22
    (``Rz^-1 = Rz^T``, Fossen 2011, Property 2.1, p. 20).
    """
    r11, r12, r21, r22 = Rz_planar_entries(angle)
    return r11 * n + r21 * e, r12 * n + r22 * e  # transpose of (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def course_tangent(chi: Real) -> tuple[Real, Real]:
    """Unit tangent ``(cos chi, sin chi)`` (north, east) of a course ``chi``
    (radians, clockwise from north): the first column of Rz(chi) (Fossen 2011,
    eq. 2.15, p. 22)."""
    r11, r12, r21, r22 = Rz_planar_entries(chi)
    return r11, r21  # first column of (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def course_normal_right(chi: Real) -> tuple[Real, Real]:
    """Unit normal to starboard ``(-sin chi, cos chi)`` (north, east) of a
    course ``chi`` (radians, clockwise from north): the second column of
    Rz(chi), the image of the body y axis (Fossen 2011, eq. 2.15, p. 22)."""
    r11, r12, r21, r22 = Rz_planar_entries(chi)
    return r12, r22  # second column of (Fossen 2011, eq. 2.15, p. 22)


@compile_ready
def course_normal_left(chi: Real) -> tuple[Real, Real]:
    """Unit normal to port ``(sin chi, -cos chi)`` (north, east) of a course
    ``chi`` (radians, clockwise from north): minus the second column of Rz(chi)
    (Fossen 2011, eq. 2.15, p. 22)."""
    r11, r12, r21, r22 = Rz_planar_entries(chi)
    return -r12, -r22  # minus the second column of (Fossen 2011, eq. 2.15, p. 22)




# ----------------------------------------------------------------------
# Skew-symmetric (cross-product) matrix
# ----------------------------------------------------------------------
@compile_ready
def skew_entries(x: Real, y: Real, z: Real) -> tuple[Real, ...]:
    """
    ``S(v)`` of ``v = (x, y, z)`` as nine row-major entries,
    ``(0, -z, y, z, 0, -x, -y, x, 0)``: ``S(v) a = v x a``, both vectors in
    one frame (Fossen 2011, eq. 2.10, p. 20). Equal, bit for bit, to
    ``rotations.skew((x, y, z)).ravel()``.
    """
    return 0.0, -z, y, z, 0.0, -x, -y, x, 0.0  # (Fossen 2011, eq. 2.10, p. 20)


@compile_ready
def skew_into(x: Real, y: Real, z: Real, out: NDArray[np.float64]) -> None:
    """Write ``S((x, y, z))`` into the given 3x3 float array ``out`` (Fossen
    2011, eq. 2.10, p. 20). Returns None."""
    _fill3x3(skew_entries(x, y, z), out)


# ----------------------------------------------------------------------
# Exponential and logarithm of a rotation vector (rotation matrix)
# ----------------------------------------------------------------------
@compile_ready
def so3_exp_entries(x: Real, y: Real, z: Real) -> tuple[Real, ...]:
    """
    ``Exp(phi) = I + A S(phi) + B S(phi)^2`` (Rodrigues), ``phi = (x, y, z)``
    the rotation vector [rad], ``t = |phi|``, ``A = sin(t)/t``,
    ``B = (1 - cos t)/t^2`` computed as ``2 (sin(t/2)/t)^2`` (no
    cancellation), as nine row-major entries (Fossen 2011, eq. 2.12, p. 21,
    with ``beta = t`` and ``lambda = phi / t``); ``S(phi)^2 = phi phi^T -
    t^2 I``. Below ``t^2 = 1e-8`` the series ``A = 1 - t^2/6 + t^4/120``,
    ``B = 1/2 - t^2/24 + t^4/720`` (switch point: the module docstring of
    ``kernels.quaternion``). Equal to ``rotations.from_rotation_vector`` to
    rounding, ``nan`` included: where ``t^2`` overflows (``t`` above about
    ``1e154``) every entry is ``nan``. ``R_hat Exp(rho_b)`` turns ``R_hat`` about BODY axes;
    ``Exp(omega h)`` is one step of ``R_dot = R S(omega)``.
    """
    t2 = x * x + y * y + z * z
    if t2 < 1e-8:  # series of sin(t)/t and (1 - cos t)/t^2 to t^4
        A = 1.0 - t2 / 6.0 * (1.0 - t2 / 20.0)
        B = 0.5 - t2 / 24.0 * (1.0 - t2 / 30.0)
    elif t2 == math.inf:  # |phi|^2 overflows: no rotation; nan, as compiled and as NumPy
        A = B = math.nan
    else:
        t = math.sqrt(t2)
        A = math.sin(t) / t  # (Fossen 2011, eq. 2.12, p. 21)
        h = math.sin(0.5 * t) / t
        B = 2.0 * h * h  # (1 - cos t)/t^2 = 2 sin^2(t/2)/t^2
    return (  # I + A S + B (phi phi^T - t^2 I) (Fossen 2011, eq. 2.12, p. 21)
        1.0 - B * (y * y + z * z), -A * z + B * (x * y), A * y + B * (x * z),
        A * z + B * (x * y), 1.0 - B * (x * x + z * z), -A * x + B * (y * z),
        -A * y + B * (x * z), A * x + B * (y * z), 1.0 - B * (x * x + y * y),
    )


@compile_ready
def so3_exp_into(x: Real, y: Real, z: Real, out: NDArray[np.float64]) -> None:
    """Write ``Exp((x, y, z))`` into the given 3x3 float array ``out``
    (Fossen 2011, eq. 2.12, p. 21). Returns None."""
    _fill3x3(so3_exp_entries(x, y, z), out)


@compile_ready
def so3_log(m: Sequence[Real]) -> tuple[Real, Real, Real]:
    """
    ``Log(R)``: the rotation vector [rad], ``|phi| <= pi``, of a rotation
    matrix given as nine row-major entries ``m`` (a tuple, or ``R.ravel()``),
    the inverse of ``so3_exp_entries``. Through the unit quaternion, as
    ``rotations.to_rotation_vector``: Shepperd's extraction (Fossen 2011,
    Algorithm 2.2, p. 32), then ``2 atan2(|eps|, eta) eps / |eps|`` (Sola
    2017, eqs. 105-106, p. 23), well conditioned at every angle including
    near ``pi``, where the sign of the axis is that of the extraction.
    """
    w, a, b, c = q_from_R(m)
    return q_to_rotation_vector(w, a, b, c)
