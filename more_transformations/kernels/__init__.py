"""
more_transformations.kernels
============================

Compile-ready plain forms of the transformations a compiled simulation loop
calls once per vehicle and step: module-level functions of floats that
return a float or a fixed-size tuple (and ``*_into`` forms that write a
given 3x3 array), written only in the arithmetic ``numba.njit`` accepts.
They are the one implementation of these transforms: the numpy functions of
``rotations``, ``angles``, ``euler`` and ``ecef`` build their matrices from
them, and the tests hold both to the same bits.

The functions are plain Python; the caller compiles them
(``numba.njit(body_to_ned)``) or calls them from its own compiled code.
Numba registers each function with
``numba.extending.register_jitable`` through the ``numba_extensions`` entry
point, so that one compiled function may call another; importing the package
never imports Numba, and a plain Python call is unchanged by it.

Modules
-------
- rotations : Rx_planar_entries, Ry_planar_entries, Rz_planar_entries,
              planar_rotate, planar_rotate_T, course_tangent,
              course_normal_right, course_normal_left
- angles    : ssa, ssa_deg, wrap_0_2pi, wrap_0_360, course_of, bearing_range
- euler     : Rzyx_entries, R_bn_into, body_to_ned, ned_to_body,
              T_euler_entries, T_euler_into, euler_rates,
              T_euler_inv_entries, T_euler_inv_into,
              body_rates, euler_from_R_entries
- ecef      : earth_rate_ned, prime_vertical_radius

Frames and signs are those of the package (Fossen 2011, Ch. 2): NED and
BODY (forward, starboard, down), ZYX Euler angles, ``R_bn`` BODY -> NED,
angles in radians, course and heading clockwise from north.
"""

from more_transformations.kernels.angles import (
    bearing_range,
    course_of,
    ssa,
    ssa_deg,
    wrap_0_2pi,
    wrap_0_360,
)
from more_transformations.kernels.ecef import (
    earth_rate_ned,
    prime_vertical_radius,
)
from more_transformations.kernels.euler import (
    R_bn_into,
    Rzyx_entries,
    T_euler_entries,
    T_euler_into,
    T_euler_inv_entries,
    T_euler_inv_into,
    body_rates,
    body_to_ned,
    euler_from_R_entries,
    euler_rates,
    ned_to_body,
)
from more_transformations.kernels.rotations import (
    Rx_planar_entries,
    Ry_planar_entries,
    Rz_planar_entries,
    course_normal_left,
    course_normal_right,
    course_tangent,
    planar_rotate,
    planar_rotate_T,
)

__all__ = [
    "Rzyx_entries",
    "Rx_planar_entries",
    "Ry_planar_entries",
    "Rz_planar_entries",
    "planar_rotate",
    "planar_rotate_T",
    "course_tangent",
    "course_normal_right",
    "course_normal_left",
    "ssa",
    "ssa_deg",
    "wrap_0_2pi",
    "wrap_0_360",
    "course_of",
    "bearing_range",
    "R_bn_into",
    "body_to_ned",
    "ned_to_body",
    "T_euler_entries",
    "T_euler_into",
    "euler_rates",
    "T_euler_inv_entries",
    "T_euler_inv_into",
    "euler_from_R_entries",
    "body_rates",
    "earth_rate_ned",
    "prime_vertical_radius",
]

