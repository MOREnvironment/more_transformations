"""Compile-ready plain forms of the BODY <-> NED kinematics of
``euler`` (ZYX Euler angles).

Module-level functions of floats (and, for the ``*_into`` forms, a given
3x3 output array), returning a float tuple of fixed size, written only in the
arithmetic ``numba.njit`` accepts. They are the one implementation of the
rotation and the Euler-rate map: ``euler.R_bn``, ``euler.T_euler`` and
``euler.T_euler_inv`` build their matrices from the same functions, so the
numpy functions and these functions give the same entries, bit for bit.

Frames: NED ``{n}`` (x north, y east, z down) and BODY ``{b}`` (x forward,
y starboard, z down) (Fossen 2011, §2.1, p. 17). Attitude ``(phi, theta,
psi)``: the ZYX Euler angles of ``{b}`` relative to ``{n}``, radians.

Equations (keys in References):

* ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` takes a BODY vector to NED,
  ``v_ned = R_bn v_body``; ``v_body = R_bn^T v_ned`` (Fossen 2011, eqs. 2.16,
  2.18, p. 22; eqs. 2.20, 2.24, p. 24). The gravity
  vector in BODY is ``ned_to_body(phi, theta, psi, 0, 0, g)``, the transpose
  applied to ``(0, 0, g)`` (``g`` times the third row of ``R_bn``); no
  separate function.
* ``Theta_dot = T(phi, theta) omega_b``, ``T = [[1, s_phi t_theta, c_phi
  t_theta], [0, c_phi, -s_phi], [0, s_phi / c_theta, c_phi / c_theta]]``
  (Fossen 2011, eq. 2.28, p. 25); ``omega_b =
  T^-1 Theta_dot``, ``T^-1 = [[1, 0, -s_theta], [0, c_phi, c_theta s_phi],
  [0, -s_phi, c_theta c_phi]]`` (Fossen 2011, eqs. 2.27-2.28, p. 25).
  ``omega_b = (p, q, r)`` is the BODY angular velocity of ``{b}`` relative
  to ``{n}``, in ``{b}``.
* At ``theta = +-pi/2`` ``T`` is singular. As in ``euler.T_euler``,
  ``|cos(theta)|`` is bounded below at 1e-12 with its sign kept
  (sign + when ``cos(theta)`` is 0): the entries are finite, of order 1e12;
  a construction of the package, no source equation. ``T^-1`` has no
  singularity.
* ``roll_pitch_from_acc``: ``phi = atan2(-f_y, -f_z)``, ``theta = atan2(f_x,
  sqrt(f_y^2 + f_z^2))`` of the specific force at rest, ``f = R_bn^T (0, 0,
  -g)`` (Fossen 2011, eqs. 11.268-11.269, p. 337; derivation in the function).
* The matrices ``T`` and ``T^-1`` for N attitudes in one call are
  ``more_transformations.euler.T_euler`` and ``T_euler_inv`` with arrays; the
  same equations and the same guard.

In a plain Python call ``body_to_ned`` and ``ned_to_body`` also take NumPy
arrays of one shape (elementwise, N copies); the ``T`` functions take
scalars only (the guard branches).

Matrix-vector products are summed left to right, ``R11 x + R12 y + R13 z``,
so a compiled run repeats to the bit; they equal ``R @ v`` of the class
methods to rounding (NumPy may sum in another order).

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, §2.1, p. 17; eqs. 2.16-2.18,
  p. 22; eqs. 2.20, 2.24, p. 24; eqs. 2.27-2.28, p. 25; eqs. 11.268-11.269, p. 337.
- Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 2nd ed. Wiley, Hoboken. Ch. 2 (the singularity of ``T`` at ``theta = +-pi/2``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from more_transformations.kernels._compile_ready import compile_ready
from more_transformations.kernels.angles import ssa

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from more_transformations.kernels._compile_ready import Real


# ----------------------------------------------------------------------
# ZYX rotation BODY -> NED
# ----------------------------------------------------------------------
@compile_ready
def _Rzyx_from_trig(
    cphi: Real, sphi: Real, cth: Real, sth: Real, cpsi: Real, spsi: Real
) -> tuple[Real, ...]:
    """The nine entries of Rzyx, row-major, from the cosines and sines of
    (phi, theta, psi). Scalars or arrays of one shape."""
    return (  # (Fossen 2011, eq. 2.18, p. 22)
        cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth,
        spsi * cth, cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi,
        -sth, cth * sphi, cth * cphi,
    )


@compile_ready
def Rzyx_entries(phi: Real, theta: Real, psi: Real) -> tuple[Real, ...]:
    """
    BODY -> NED rotation ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` as its nine
    entries, row-major: ``(R11, R12, R13, R21, R22, R23, R31, R32, R33)``.

    Parameters
    ----------
    phi, theta, psi : float
        Roll, pitch, yaw in radians (ZYX convention). ``v_ned = R_bn v_body``.

    Returns
    -------
    tuple of 9 floats
        Equal, bit for bit, to ``euler.R_bn(phi, theta,
        psi).ravel()`` (Fossen 2011, eqs. 2.16, 2.18, p. 22). Finite at theta = +-pi/2.
    """
    return _Rzyx_from_trig(np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi))


# ----------------------------------------------------------------------
# 3x3 helpers on row-major entry tuples
# ----------------------------------------------------------------------
@compile_ready
def _mat3_vec(m: Sequence[Real], x: Real, y: Real, z: Real) -> tuple[Real, Real, Real]:
    """``M (x, y, z)`` for ``M`` given as nine row-major entries."""
    return (
        m[0] * x + m[1] * y + m[2] * z,
        m[3] * x + m[4] * y + m[5] * z,
        m[6] * x + m[7] * y + m[8] * z,
    )


@compile_ready
def _mat3T_vec(m: Sequence[Real], x: Real, y: Real, z: Real) -> tuple[Real, Real, Real]:
    """``M^T (x, y, z)`` for ``M`` given as nine row-major entries."""
    return (
        m[0] * x + m[3] * y + m[6] * z,
        m[1] * x + m[4] * y + m[7] * z,
        m[2] * x + m[5] * y + m[8] * z,
    )


@compile_ready
def _fill3x3(m: Sequence[Real], out: NDArray[np.float64]) -> None:
    """Write nine row-major entries into the 3x3 array ``out``."""
    out[0, 0] = m[0]
    out[0, 1] = m[1]
    out[0, 2] = m[2]
    out[1, 0] = m[3]
    out[1, 1] = m[4]
    out[1, 2] = m[5]
    out[2, 0] = m[6]
    out[2, 1] = m[7]
    out[2, 2] = m[8]


# ----------------------------------------------------------------------
# Rotation BODY <-> NED
# ----------------------------------------------------------------------
@compile_ready
def R_bn_into(phi: Real, theta: Real, psi: Real, out: NDArray[np.float64]) -> None:
    """
    Write ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` (BODY -> NED) into the given
    3x3 float array ``out`` (Fossen 2011, eqs. 2.16, 2.18, p. 22). Equal, bit
    for bit, to ``euler.R_bn(phi, theta, psi)``. Returns None.
    """
    _fill3x3(Rzyx_entries(phi, theta, psi), out)  # (Fossen 2011, eq. 2.18, p. 22)


@compile_ready
def body_to_ned(phi: Real, theta: Real, psi: Real, x: Real, y: Real, z: Real) -> tuple[Real, ...]:
    """
    ``(n, e, d) = R_bn (x, y, z)``: a BODY vector (forward, starboard, down)
    in NED components (Fossen 2011, eqs. 2.18, 2.20, pp. 22-24). Radians in;
    the vector in any unit, out in the same unit.
    """
    return _mat3_vec(Rzyx_entries(phi, theta, psi), x, y, z)  # (Fossen 2011, eq. 2.20, p. 24)


@compile_ready
def ned_to_body(phi: Real, theta: Real, psi: Real, n: Real, e: Real, d: Real) -> tuple[Real, ...]:
    """
    ``(x, y, z) = R_bn^T (n, e, d)``: a NED vector in BODY components
    (forward, starboard, down) (Fossen 2011, eqs. 2.17, 2.24, pp. 22-24).
    Gravity in BODY: ``ned_to_body(phi, theta, psi, 0.0, 0.0, g)``.
    """
    return _mat3T_vec(Rzyx_entries(phi, theta, psi), n, e, d)  # (Fossen 2011, eq. 2.24, p. 24)


# ----------------------------------------------------------------------
# Euler-rate map T and its inverse
# ----------------------------------------------------------------------
@compile_ready
def _cos_theta_guarded(cth: Real) -> Real:
    """``cos(theta)`` bounded below at 1e-12 in magnitude, sign kept (+ at 0):
    the guard of ``T_euler_fossen``; no source equation."""
    if abs(cth) > 1e-12:
        return cth
    if cth == 0.0:
        return 1e-12
    return math.copysign(1e-12, cth)


@compile_ready
def _T_from_trig(sphi: Real, cphi: Real, sth: Real, cth_guarded: Real) -> tuple[Real, ...]:
    """The nine entries of T, row-major (Fossen 2011, eq. 2.28, p. 25)."""
    tth = sth / cth_guarded  # tan theta of (Fossen 2011, eq. 2.28, p. 25)
    return (  # (Fossen 2011, eq. 2.28, p. 25)
        1.0, sphi * tth, cphi * tth,
        0.0, cphi, -sphi,
        0.0, sphi / cth_guarded, cphi / cth_guarded,
    )


@compile_ready
def _T_inv_from_trig(sphi: Real, cphi: Real, sth: Real, cth: Real) -> tuple[Real, ...]:
    """The nine entries of T^-1, row-major (Fossen 2011, eqs. 2.27-2.28, p. 25)."""
    return (  # (Fossen 2011, eq. 2.28, p. 25)
        1.0, 0.0, -sth,
        0.0, cphi, cth * sphi,
        0.0, -sphi, cth * cphi,
    )


@compile_ready
def T_euler_entries(phi: Real, theta: Real) -> tuple[Real, ...]:
    """
    The Euler-rate map ``T(phi, theta)`` (BODY angular velocity -> Euler
    rates) as nine row-major entries, ``|cos(theta)|`` bounded below at
    1e-12 (Fossen 2011, eq. 2.28, p. 25). Equal, bit for
    bit, to ``euler.T_euler(phi, theta).ravel()``.
    """
    return _T_from_trig(np.sin(phi), np.cos(phi), np.sin(theta), _cos_theta_guarded(np.cos(theta)))


@compile_ready
def T_euler_into(phi: Real, theta: Real, out: NDArray[np.float64]) -> None:
    """Write ``T(phi, theta)`` into the given 3x3 float array ``out``
    (Fossen 2011, eq. 2.28, p. 25). Returns None."""
    _fill3x3(T_euler_entries(phi, theta), out)


@compile_ready
def euler_rates(phi: Real, theta: Real, p: Real, q: Real, r: Real) -> tuple[Real, ...]:
    """
    ``(phi_dot, theta_dot, psi_dot) = T(phi, theta) (p, q, r)``: the Euler
    rates of the BODY angular velocity ``(p, q, r)`` (rad/s, in BODY)
    (Fossen 2011, eq. 2.28, p. 25), with the guard of ``T_euler_entries`` at
    ``theta = +-pi/2``.
    """
    return _mat3_vec(T_euler_entries(phi, theta), p, q, r)  # (Fossen 2011, eq. 2.28, p. 25)


@compile_ready
def T_euler_inv_entries(phi: Real, theta: Real) -> tuple[Real, ...]:
    """
    The inverse map ``T^-1(phi, theta)`` (Euler rates -> BODY angular
    velocity) as nine row-major entries (Fossen 2011, eqs. 2.27-2.28, p. 25).
    Equal, bit for bit, to ``euler.T_euler_inv(phi,
    theta).ravel()``. No singularity.
    """
    return _T_inv_from_trig(np.sin(phi), np.cos(phi), np.sin(theta), np.cos(theta))


@compile_ready
def T_euler_inv_into(phi: Real, theta: Real, out: NDArray[np.float64]) -> None:
    """Write ``T^-1(phi, theta)`` into the given 3x3 float array ``out``
    (Fossen 2011, eqs. 2.27-2.28, p. 25). Returns None."""
    _fill3x3(T_euler_inv_entries(phi, theta), out)


@compile_ready
def body_rates(
    phi: Real, theta: Real, phi_dot: Real, theta_dot: Real, psi_dot: Real
) -> tuple[Real, ...]:
    """
    ``(p, q, r) = T^-1(phi, theta) (phi_dot, theta_dot, psi_dot)``: the BODY
    angular velocity (rad/s, in BODY) of the Euler rates (Fossen 2011,
    eqs. 2.27-2.28, p. 25).
    """
    return _mat3_vec(T_euler_inv_entries(phi, theta), phi_dot, theta_dot, psi_dot)  # (Fossen 2011, eq. 2.27, p. 25)


# ----------------------------------------------------------------------
# Euler angles from the entries of R_bn (Fossen 2011, Algorithm 2.3)
# ----------------------------------------------------------------------
_GIMBAL_TOL = 1.4901161193847656e-08  # sqrt(2^-52): balances the phi, psi error u / c of the regular branch against the O(c) error of the phi = 0 branch (see euler_from_R_entries); no source equation


@compile_ready
def euler_from_R_entries(
    r11: Real, r12: Real, r21: Real, r22: Real, r31: Real, r32: Real, r33: Real
) -> tuple[Real, Real, Real]:
    """
    ZYX Euler angles (phi, theta, psi) from entries of R_bn (Fossen 2011,
    Algorithm 2.3, eqs. 2.77-2.81, p. 33). From eq. 2.18, R32 = cos(theta)
    sin(phi) and R33 = cos(theta) cos(phi), so c = cos(theta) =
    sqrt(R32^2 + R33^2) >= 0 and theta = atan2(-R31, c) (eq. 2.79 in its tan
    form, valid up to theta = +-90 deg); phi = atan2(R32, R33), psi =
    atan2(R21, R11) (eqs. 2.78, 2.80). For c <= _GIMBAL_TOL, that is, near
    theta = +-90 deg where eqs. 2.78 and 2.80 are undefined at c = 0, phi = 0
    and psi = atan2(-R12, R22) (eq. 2.18 with phi = 0; construction of this
    module). phi and psi are wrapped to (-pi, pi].

    Error expectations, with the rotation ``R(phi, theta, psi)`` rebuilt from
    the result compared with the input matrix. Regular branch (c >
    _GIMBAL_TOL): entries of the input are taken to carry an absolute error of
    order ``u = 2^-53`` (binary64, unit-scale matrix, as from a quaternion or a
    product of rotations); ``atan2`` then gives phi and psi to ``O(u / c)``. At
    ``c = _GIMBAL_TOL`` that is about ``u / c = 7e-9`` rad; far from the
    gimbal it is a few ``1e-16``. Gimbal branch (c <= _GIMBAL_TOL): fixing
    phi = 0 drops a rotation of angle ~c, so the rebuilt matrix differs from
    the input by ``O(c)`` per entry, at most about ``2 c <= 3e-8`` (measured
    2.0e-8 at ``theta = pi/2 - 1e-8``); for an input exactly at
    ``theta = +-pi/2`` (``c`` of the order of ``1e-16``) the difference is
    about ``2e-16``. Balancing ``u / c`` against ``c`` gives ``c ~ sqrt(u)``;
    that fixes the scale, not a unique coefficient (an optimum depends on the
    entry-error bound and on the error norm chosen), and ``_GIMBAL_TOL`` is
    ``sqrt(2 u)``. theta is not snapped: it is ``atan2(-R31, c)`` on both
    branches.
    """
    c = math.sqrt(r32 * r32 + r33 * r33)
    theta = math.atan2(-r31, c)  # (Fossen 2011, eq. 2.79, tan form; c = cos(theta) from eq. 2.77)
    if c > _GIMBAL_TOL:
        phi = ssa(math.atan2(r32, r33))  # (eq. 2.78)
        psi = ssa(math.atan2(r21, r11))  # (eq. 2.80)
    else:
        phi = 0.0
        psi = ssa(math.atan2(-r12, r22))  # (eq. 2.18 with phi = 0)
    return phi, theta, psi


# ----------------------------------------------------------------------
# Roll and pitch of a body at rest from the specific force
# ----------------------------------------------------------------------
@compile_ready
def roll_pitch_from_acc(fx: Real, fy: Real, fz: Real) -> tuple[Real, Real]:
    """
    ``(phi, theta)``: roll and pitch [rad] of a body at rest from the specific
    force ``f = (fx, fy, fz)`` in BODY (FRD), NED (accelerometer levelling):
    ``phi = atan2(-fy, -fz)``, ``theta = atan2(fx, sqrt(fy^2 + fz^2))``.

    Derivation. At rest an accelerometer measures the reaction to gravity,
    ``f = R_bn^T (0, 0, -g)`` in NED with z down. The third row of
    ``R_bn = Rz(psi) Ry(theta) Rx(phi)`` (Fossen 2011, eq. 2.18, p. 22) is
    ``(-sin theta, cos theta sin phi, cos theta cos phi)``, so
    ``f = (g sin theta, -g cos theta sin phi, -g cos theta cos phi)``. Hence
    ``fy / fz = tan phi`` and ``sqrt(fy^2 + fz^2) = g cos theta``, with
    ``cos theta >= 0`` for ``theta`` in ``[-pi/2, pi/2]``, and any ``g > 0``
    cancels: ``phi = atan2(-fy, -fz)`` and ``theta = atan2(fx, sqrt(fy^2 +
    fz^2))``. The yaw does not enter (the third row of ``R_bn`` has no
    ``psi``). ``phi`` is wrapped with ``ssa`` into ``(-pi, pi]``: ``atan2(-0.0,
    fz > 0)`` would give ``-pi`` (a result of ``(-pi, pi]`` is returned
    unchanged). At ``theta = +-pi/2`` (``fy = fz = 0``) ``phi`` is undefined
    and the sign of the zeros decides. ``fx``, ``fy`` and ``fz`` in one unit
    (m/s^2 or g); a moving vehicle adds its own acceleration to ``f``, so the
    result is valid at rest or in unaccelerated motion only.
    ``ned_to_body(phi, theta, 0, 0, 0, -g)`` is the forward model.
    ``attitude_determination.roll_pitch_from_acc`` (NumPy and CasADi) gives
    the same bits.
    """
    phi = ssa(np.arctan2(-fy, -fz))  # (Fossen 2011, eq. 11.268, p. 337); ssa: (-pi, pi]
    # fy * fy, not fy**2: a scalar power goes through libm's pow, which is not correctly rounded and raises
    # OverflowError on a large Python float; the product is exact-rounded, as NumPy's array square and numba
    theta = np.arctan2(fx, np.sqrt(fy * fy + fz * fz))  # (Fossen 2011, eq. 11.269, p. 337)
    return phi, theta
