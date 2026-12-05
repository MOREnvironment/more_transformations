"""
more_transformations.kernels
============================

Compile-ready plain forms of the transformations a compiled simulation loop
calls once per vehicle and step: module-level functions of floats that
return a float or a fixed-size tuple (and ``*_into`` forms that write a
given 3x3 array), written only in the arithmetic ``numba.njit`` accepts.
A rotation matrix passed in is given as its nine row-major entries (a
tuple, or ``R.ravel()``), a quaternion as its four components, scalar first.
The planar rotations, angle wraps, Euler-angle matrices and maps and the
Earth quantities are the one implementation of these transforms: the numpy
functions of ``rotations``, ``angles``, ``euler`` and ``ecef`` build their
results from them, and the tests hold both to the same bits. The skew
matrix is the same bits as ``rotations.skew``. The quaternion kernels and
the rotation-vector exponential and logarithm are compile-ready forms of
``quaternion`` and ``rotations`` functions that keep their own vectorised
NumPy form; the tests hold each pair to rounding.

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
              course_normal_right, course_normal_left, skew_entries,
              skew_into, so3_exp_entries, so3_exp_into, so3_log
- quaternion: q_normalize, q_conjugate, q_multiply, R_from_q_entries,
              R_from_q_into, q_body_to_ned, q_ned_to_body, q_from_R,
              q_from_rotation_vector, q_to_rotation_vector
- angles    : ssa, ssa_deg, wrap_0_2pi, wrap_0_360, course_of, roll_of,
              bearing_range
- euler     : Rzyx_entries, R_bn_into, body_to_ned, ned_to_body,
              T_euler_entries, T_euler_into, euler_rates,
              T_euler_inv_entries, T_euler_inv_into,
              body_rates, euler_from_R_entries, roll_pitch_from_acc
- ecef      : earth_rate_ned, prime_vertical_radius, meridian_radius,
              transport_rate_ned

Frames and signs are those of the package (Fossen 2011, Ch. 2): NED and
BODY (forward, starboard, down), ZYX Euler angles, ``R_bn`` BODY -> NED,
angles in radians, course and heading clockwise from north; unit
quaternions scalar first, ``R(q)`` BODY -> NED (Fossen 2011, eqs.
2.56-2.58); a rotation vector turns about the axes of the frame it is
written in (``R_hat Exp(rho_b)``: BODY).
"""

from more_transformations.kernels.angles import (
    bearing_range,
    course_of,
    roll_of,
    ssa,
    ssa_deg,
    wrap_0_2pi,
    wrap_0_360,
)
from more_transformations.kernels.ecef import (
    earth_rate_ned,
    meridian_radius,
    prime_vertical_radius,
    transport_rate_ned,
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
    roll_pitch_from_acc,
)
from more_transformations.kernels.quaternion import (
    R_from_q_entries,
    R_from_q_into,
    q_body_to_ned,
    q_conjugate,
    q_from_R,
    q_from_rotation_vector,
    q_multiply,
    q_ned_to_body,
    q_normalize,
    q_to_rotation_vector,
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
    skew_entries,
    skew_into,
    so3_exp_entries,
    so3_exp_into,
    so3_log,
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
    "skew_entries",
    "skew_into",
    "so3_exp_entries",
    "so3_exp_into",
    "so3_log",
    "ssa",
    "ssa_deg",
    "wrap_0_2pi",
    "wrap_0_360",
    "course_of",
    "roll_of",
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
    "roll_pitch_from_acc",
    "earth_rate_ned",
    "prime_vertical_radius",
    "meridian_radius",
    "transport_rate_ned",
    "q_normalize",
    "q_conjugate",
    "q_multiply",
    "R_from_q_entries",
    "R_from_q_into",
    "q_body_to_ned",
    "q_ned_to_body",
    "q_from_R",
    "q_from_rotation_vector",
    "q_to_rotation_vector",
]

