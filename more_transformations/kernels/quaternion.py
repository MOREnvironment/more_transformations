"""Compile-ready plain forms of the unit-quaternion operations of ``quaternion``.

Module-level functions of floats (a quaternion is passed as its four
components, a rotation matrix as its nine row-major entries ``m``: a tuple
of nine floats or a NumPy array of nine, ``R.ravel()``), returning a float
tuple of fixed size, written only in the arithmetic ``numba.njit`` accepts.
They use the ``math`` functions of floats, so a plain call and a compiled
call use the same libm; they take scalars only (they branch). A NaN input
gives NaN, never an exception, except where a refusal is stated.

The numpy functions of ``quaternion`` keep their own vectorised form; the
tests hold each kernel to the numpy function it mirrors, to rounding.

Frames and convention: NED ``{n}`` (x north, y east, z down) and BODY
``{b}`` (x forward, y starboard, z down) (Fossen 2011, §2.1, p. 17). The
unit quaternion ``q = [eta, eps1, eps2, eps3]`` is scalar first, with the
product below (Hamilton, ``i j = k``) (Fossen 2011, eqs. 2.51-2.55, p. 28;
Sola 2017, eqs. 12-13, pp. 6-7). It gives the BODY -> NED rotation,
``v_ned = R(q) v_body`` (Fossen 2011, eqs. 2.56-2.58, pp. 28-29), the same
``R_bn`` as ``Rz(psi) Ry(theta) Rx(phi)`` of the Euler kernels. ``q`` and
``-q`` give the same rotation.

Equations (keys in References):

* Normalisation ``q / |q|`` (Fossen 2011, Algorithm 2.1, step 3, p. 31);
  ``|q| < 1e-15`` raises ``ValueError`` (the threshold of
  ``quaternion.normalize``).
* Conjugate ``q* = [eta, -eps]`` (Fossen 2011, p. 338); product
  ``q1 x q2 = [eta1 eta2 - eps1^T eps2, eta1 eps2 + eta2 eps1 + eps1 x eps2]``
  (Fossen 2011, eq. 11.278, p. 338), so that ``R(q1 x q2) = R(q1) R(q2)``
  (Sola 2017, eq. 121, p. 25): with ``q1 = q_nb`` and ``q2 = q_bc`` the
  product is ``q_nc``.
* ``R(q)``, the entries of Fossen 2011, eq. 2.58, p. 29, after the
  normalisation. ``q_body_to_ned`` applies ``R(q)``, ``q_ned_to_body`` its
  transpose (Fossen 2011, eq. 2.57, p. 28, with Property 2.1, p. 20).
* ``q`` from ``R``: Shepperd's extraction as Fossen 2011, Algorithm 2.2,
  p. 32, states it (the largest of ``tr R, R11, R22, R33`` picks the
  branch), then the normalisation and the sign ``eta >= 0``, the branch
  rule of ``quaternion.from_R_bn``.
* Exponential of a rotation vector ``phi`` [rad]: ``Exp(phi) = [cos(t/2),
  sin(t/2) phi / t]``, ``t = |phi|`` (Sola 2017, eq. 101, p. 22). Below
  ``t^2 = 1e-8`` the factor ``sin(t/2)/t`` is its series
  ``1/2 - t^2/48 + t^4/3840``.
* Logarithm: ``Log(q) = 2 atan2(|eps|, eta) eps / |eps|`` (Sola 2017,
  eqs. 105a-b, p. 23), with ``eta >= 0`` chosen (``-q`` used when
  ``eta < 0``), so ``|Log(q)| <= pi``; below ``|eps|^2 = 1e-8 eta^2`` the
  series ``2 eps / eta (1 - |eps|^2 / (3 eta^2))`` (Sola 2017, eq. 106,
  p. 23). Both forms depend on ``eps / eta`` only, so a non-unit ``q`` gives
  the logarithm of ``q / |q|`` without the division, for ``|eps|`` up to about
  ``1e154`` (beyond it ``|eps|^2`` overflows and the result is ``nan``). At ``eta = 0`` (a half
  turn) ``|Log(q)| = pi`` and the axis has the sign of ``eps``.
* The switch points of the series (here and in ``rotations.so3_exp_entries``)
  are a numerical choice of the package (no source equation). There the
  truncation error of each series is far below half an ulp: about ``1e-28``
  (``t^6`` terms at ``t^2 = 1e-8``) for the exponentials and ``|eps|^4 /
  (5 eta^4)``, about ``2e-17`` relative, for the logarithm. The closed forms
  have no cancellation (``(1 - cos t)/t^2`` is computed as ``2 (sin(t/2)/t)^2``),
  so the switch only has to avoid ``0/0``.
* The error of a multiplicative filter: ``q_true = q_hat x Exp(rho_b)`` is
  ``R_true = R_hat Exp(rho_b)``, ``rho_b`` the small rotation in BODY
  (Sola 2017, eq. 121, p. 25, with the exponentials above).

References
----------
- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
  Control*, 1st ed. John Wiley & Sons, Chichester. Ch. 2, §2.1, p. 17;
  Property 2.1, p. 20; eqs. 2.51-2.58, pp. 28-29; Algorithms 2.1-2.2,
  pp. 31-32; Ch. 11, eq. 11.278, p. 338.
- Sola, J. (2017). Quaternion kinematics for the error-state Kalman filter.
  arXiv:1711.02508. Eqs. 12-13, pp. 6-7; eqs. 101, 105-106, pp. 22-23;
  eq. 121, p. 25.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from more_transformations.kernels._compile_ready import compile_ready
from more_transformations.kernels.euler import _fill3x3, _mat3_vec, _mat3T_vec

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from numpy.typing import NDArray

    from more_transformations.kernels._compile_ready import Real


# ----------------------------------------------------------------------
# Quaternion algebra
# ----------------------------------------------------------------------
@compile_ready
def q_normalize(eta: Real, e1: Real, e2: Real, e3: Real) -> tuple[Real, Real, Real, Real]:
    """``q / |q|`` (Fossen 2011, Algorithm 2.1, step 3, p. 31). Raises
    ``ValueError`` when ``|q| < 1e-15``, as ``quaternion.normalize``."""
    n = math.sqrt(eta * eta + e1 * e1 + e2 * e2 + e3 * e3)
    if n < 1e-15:  # the threshold of quaternion.normalize
        raise ValueError("Zero-norm quaternion.")
    return eta / n, e1 / n, e2 / n, e3 / n


@compile_ready
def q_conjugate(eta: Real, e1: Real, e2: Real, e3: Real) -> tuple[Real, Real, Real, Real]:
    """``q* = [eta, -eps]``, the inverse rotation of a unit ``q`` (Fossen
    2011, p. 338)."""
    return eta, -e1, -e2, -e3


@compile_ready
def q_multiply(
    a0: Real, a1: Real, a2: Real, a3: Real, b0: Real, b1: Real, b2: Real, b3: Real
) -> tuple[Real, Real, Real, Real]:
    """
    Product ``a x b`` of ``a = [a0, a1, a2, a3]`` and ``b = [b0, b1, b2, b3]``
    (scalar first): ``[a0 b0 - a_v . b_v, a0 b_v + b0 a_v + a_v x b_v]``
    (Fossen 2011, eq. 11.278, p. 338). ``R(a x b) = R(a) R(b)``:
    ``q_nb x q_bc = q_nc`` (Sola 2017, eq. 121, p. 25). No normalisation.
    """
    return (  # (Fossen 2011, eq. 11.278, p. 338)
        a0 * b0 - (a1 * b1 + a2 * b2 + a3 * b3),
        a0 * b1 + b0 * a1 + (a2 * b3 - a3 * b2),
        a0 * b2 + b0 * a2 + (a3 * b1 - a1 * b3),
        a0 * b3 + b0 * a3 + (a1 * b2 - a2 * b1),
    )


# ----------------------------------------------------------------------
# Rotation matrix BODY -> NED from a quaternion, and back
# ----------------------------------------------------------------------
@compile_ready
def R_from_q_entries(eta: Real, e1: Real, e2: Real, e3: Real) -> tuple[Real, ...]:
    """
    ``R(q)`` (BODY -> NED, ``v_ned = R(q) v_body``) as nine row-major
    entries, after ``q / |q|`` (Fossen 2011, eq. 2.58, p. 29). Equal to
    ``quaternion.R_bn(q).ravel()`` to rounding. Raises ``ValueError`` when
    ``|q| < 1e-15``.
    """
    w, x, y, z = q_normalize(eta, e1, e2, e3)
    return (  # (Fossen 2011, eq. 2.58, p. 29)
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    )


@compile_ready
def R_from_q_into(eta: Real, e1: Real, e2: Real, e3: Real, out: NDArray[np.float64]) -> None:
    """Write ``R(q)`` (BODY -> NED) into the given 3x3 float array ``out``
    (Fossen 2011, eq. 2.58, p. 29). Returns None."""
    _fill3x3(R_from_q_entries(eta, e1, e2, e3), out)


@compile_ready
def q_body_to_ned(
    eta: Real, e1: Real, e2: Real, e3: Real, x: Real, y: Real, z: Real
) -> tuple[Real, Real, Real]:
    """``(n, e, d) = R(q) (x, y, z)``: a BODY vector (forward, starboard,
    down) in NED components (Fossen 2011, eqs. 2.57-2.58, pp. 28-29), as
    ``quaternion.body_to_ned(v, q)``."""
    return _mat3_vec(R_from_q_entries(eta, e1, e2, e3), x, y, z)  # (Fossen 2011, eq. 2.57, p. 28)


@compile_ready
def q_ned_to_body(
    eta: Real, e1: Real, e2: Real, e3: Real, n: Real, e: Real, d: Real
) -> tuple[Real, Real, Real]:
    """``(x, y, z) = R(q)^T (n, e, d)``: a NED vector in BODY components
    (Fossen 2011, eq. 2.57, p. 28, with Property 2.1, p. 20), as
    ``quaternion.ned_to_body(v, q)``. Gravity in BODY:
    ``q_ned_to_body(eta, e1, e2, e3, 0.0, 0.0, g)``."""
    return _mat3T_vec(R_from_q_entries(eta, e1, e2, e3), n, e, d)


@compile_ready
def q_from_R(m: Sequence[Real]) -> tuple[Real, Real, Real, Real]:
    """
    Unit quaternion ``[eta, eps1, eps2, eps3]`` (``eta >= 0``) of a BODY ->
    NED rotation matrix given as nine row-major entries ``m`` (a tuple, or
    ``R.ravel()``): Shepperd's extraction as Fossen 2011, Algorithm 2.2,
    p. 32, states it, then the normalisation and the sign, as
    ``quaternion.from_R_bn``.
    """
    R11, R12, R13 = m[0], m[1], m[2]
    R21, R22, R23 = m[3], m[4], m[5]
    R31, R32, R33 = m[6], m[7], m[8]
    tr = R11 + R22 + R33  # R44 = tr R (Fossen 2011, Algorithm 2.2, step 2, p. 32)
    if tr > max(R11, R22, R33):  # i = 4 (step 3)
        s = 2.0 * math.sqrt(1.0 + tr)  # 2 p4 (step 4, sign +)
        w, x, y, z = 0.25 * s, (R32 - R23) / s, (R13 - R31) / s, (R21 - R12) / s  # (steps 5-6)
    elif R11 >= R22 and R11 >= R33:  # i = 1
        s = 2.0 * math.sqrt(1.0 + R11 - R22 - R33)  # 2 p1 (step 4)
        w, x, y, z = (R32 - R23) / s, 0.25 * s, (R12 + R21) / s, (R13 + R31) / s  # (steps 5-6)
    elif R22 >= R33:  # i = 2
        s = 2.0 * math.sqrt(1.0 + R22 - R11 - R33)  # 2 p2 (step 4)
        w, x, y, z = (R13 - R31) / s, (R12 + R21) / s, 0.25 * s, (R23 + R32) / s  # (steps 5-6)
    else:  # i = 3
        s = 2.0 * math.sqrt(1.0 + R33 - R11 - R22)  # 2 p3 (step 4)
        w, x, y, z = (R21 - R12) / s, (R13 + R31) / s, (R23 + R32) / s, 0.25 * s  # (steps 5-6)
    # not part of Algorithm 2.2 (exact for R in SO(3)): a guard against round-off in R
    w, x, y, z = q_normalize(w, x, y, z)
    if w < 0.0:  # either sign of p_i is allowed (step 4); eta >= 0 is chosen
        return -w, -x, -y, -z
    return w, x, y, z


# ----------------------------------------------------------------------
# Exponential and logarithm (rotation vector <-> unit quaternion)
# ----------------------------------------------------------------------
@compile_ready
def q_from_rotation_vector(x: Real, y: Real, z: Real) -> tuple[Real, Real, Real, Real]:
    """
    ``Exp(phi) = [cos(t/2), sin(t/2) phi / t]``, ``t = |phi|``, the unit
    quaternion of the turn by ``t`` rad about ``phi / t`` (Sola 2017,
    eq. 101, p. 22); below ``t^2 = 1e-8`` the factor ``sin(t/2)/t`` by its
    series (module docstring). As ``quaternion.from_rotation_vector``; where
    ``t^2`` overflows (``t`` above about ``1e154``) every component is ``nan``.
    ``q_hat x Exp(rho_b)`` turns ``q_hat`` about BODY axes.
    """
    t2 = x * x + y * y + z * z
    if t2 == math.inf:  # |phi|^2 overflows: no rotation; nan, as compiled and as NumPy
        return math.nan, math.nan, math.nan, math.nan
    t = math.sqrt(t2)
    if t2 < 1e-8:  # series of sin(t/2)/t: 1/2 - t^2/48 + t^4/3840
        k = 0.5 - t2 / 48.0 * (1.0 - t2 / 80.0)
    else:
        k = math.sin(0.5 * t) / t  # (Sola 2017, eq. 101, p. 22)
    return math.cos(0.5 * t), k * x, k * y, k * z  # (Sola 2017, eq. 101, p. 22)


@compile_ready
def q_to_rotation_vector(eta: Real, e1: Real, e2: Real, e3: Real) -> tuple[Real, Real, Real]:
    """
    ``Log(q)``: the rotation vector [rad], ``|phi| <= pi``, of ``q / |q|``,
    the inverse of ``q_from_rotation_vector``; ``q`` and ``-q`` give the same
    vector except at a half turn (Sola 2017, eqs. 105a-b, 106, p. 23; module
    docstring). As ``quaternion.to_rotation_vector``. Raises ``ValueError``
    when ``|q| < 1e-15``; gives ``nan`` where ``|eps|^2`` overflows (``|eps|``
    above about ``1e154``), as ``quaternion.to_rotation_vector``.
    """
    if eta * eta + e1 * e1 + e2 * e2 + e3 * e3 < 1e-30:  # |q| < 1e-15, as q_normalize
        raise ValueError("Zero-norm quaternion.")
    if eta < 0.0:  # the shorter of the two rotations, angle <= pi
        eta, e1, e2, e3 = -eta, -e1, -e2, -e3
    n2 = e1 * e1 + e2 * e2 + e3 * e3
    if n2 < 1e-8 * (eta * eta):  # (Sola 2017, eq. 106, p. 23)
        f = 2.0 / eta * (1.0 - n2 / (3.0 * (eta * eta)))
    elif n2 == math.inf:  # |eps|^2 overflows: atan2/inf would give 0, a wrong vector; nan
        return math.nan, math.nan, math.nan
    else:
        n = math.sqrt(n2)
        f = 2.0 * math.atan2(n, eta) / n  # (Sola 2017, eqs. 105a-b, p. 23)
    return f * e1, f * e2, f * e3
