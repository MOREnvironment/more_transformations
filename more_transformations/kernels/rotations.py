"""Compile-ready plain forms of the planar rotations of ``rotations``.

Module-level functions of floats, returning a float or a fixed-size tuple,
written only in the arithmetic ``numba.njit`` accepts (``numpy`` scalar
functions, no keyword-only arguments, no Python objects). They are the one
implementation: ``rotations.Rx``, ``Ry`` and ``Rz`` call them, so the numpy
functions and these functions give the same bits.

Equations (keys in References):

* ``Rz(chi)`` restricted to the north-east plane, ``[[c, -s], [s, c]]``,
  ``c = cos chi``, ``s = sin chi`` (Fossen 2011, eq. 2.15, p. 22). Its first
  column ``(c, s)`` is the unit tangent of a course ``chi`` (clockwise from
  north, seen from above, z down); its second column ``(-s, c)`` is the unit
  normal to starboard (right) of that course, ``(s, -c)`` the normal to port
  (left). ``planar_rotate`` applies it (path frame -> north-east),
  ``planar_rotate_T`` its transpose (north-east -> path frame: along-track,
  cross-track to starboard). Columns and transpose of eq. 2.15, no new source.

Every function also takes NumPy arrays in a plain Python call (the
arithmetic is elementwise); under ``numba.njit`` it is typed for the scalars
it is called with.

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, eq. 2.15, p. 22.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from more_transformations.kernels._compile_ready import compile_ready

if TYPE_CHECKING:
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


