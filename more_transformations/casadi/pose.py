"""CasADi form of `more_transformations.pose`: rigid poses ``(p, R)``.

Same names and signatures as the NumPy module, for one pose at a time: ``p`` a column of three
elements and ``R`` a 3 x 3 matrix. See the NumPy module for the equations. Value-dependent branches
(the Taylor series of the coefficients of ``V`` near zero rotation) are ``ca.if_else`` choosing the
branch the NumPy twin chooses, with a safe denominator in the branch not taken so that derivatives
stay finite.

References
----------
.. [1] Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics.
   arXiv:1812.01537. Eqs. 134-135 (SO(3)) and 145-146, 154-155 and 168-175 (SE(3)), 181; eqs. 20 and 29-34
   (adjoint) and Example 6, p. 7.
.. [2] Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer Graphics*,
   19(3), 245-254, sec. 3.3, p. 248.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi import quaternion as _quaternion
from more_transformations.casadi import rotations as _rotations
from more_transformations.casadi.rotations import skew
from more_transformations.casadi.utils import _mat, _scalar, _vec

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike

__all__ = ["compose", "invert", "transform_point", "interpolate", "exp", "log", "to_matrix", "from_matrix", "adjoint"]

_ROW_TOL = 1e-12  # as the NumPy twin
_ROTATION_TOL = 1e-9

_SMALL = 0.05  # [rad] below this angle the coefficients of V are evaluated by their Taylor series


def compose(p1: CasadiLike, R1: CasadiLike, p2: CasadiLike, R2: CasadiLike) -> tuple[Casadi, Casadi]:
    """Composition of two poses, ``(p1 + R1 p2, R1 R2)``.

    Parameters
    ----------
    p1, p2 : SX, MX, DM or sequence
        Positions, three elements [m].
    R1, R2 : SX, MX, DM or nested sequence
        3x3 rotation matrices from the body to the world frame.

    Returns
    -------
    p, R : SX, MX or DM
        A column of three elements and a 3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.compose`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 171.
    """
    p1, p2 = _vec(p1, 3, "p1"), _vec(p2, 3, "p2")
    R1, R2 = _mat(R1, 3, 3, "R1"), _mat(R2, 3, 3, "R2")
    return p1 + R1 @ p2, R1 @ R2


def invert(p: CasadiLike, R: CasadiLike) -> tuple[Casadi, Casadi]:
    """Inverse of a pose, ``(-R^T p, R^T)``.

    Parameters
    ----------
    p : SX, MX, DM or sequence
        Position, three elements [m].
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix from the body to the world frame.

    Returns
    -------
    p, R : SX, MX or DM
        A column of three elements and a 3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.invert`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 170.
    """
    p, R = _vec(p, 3, "p"), _mat(R, 3, 3, "R")
    return -R.T @ p, R.T


def transform_point(x: CasadiLike, p: CasadiLike, R: CasadiLike) -> Casadi:
    """Point of a pose: the body point ``x`` in the world frame, ``p + R x``.

    Parameters
    ----------
    x : SX, MX, DM or sequence
        Point in the body frame, three elements [m].
    p : SX, MX, DM or sequence
        Position of the body in the world frame, three elements [m].
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix from the body to the world frame.

    Returns
    -------
    SX, MX or DM
        Column of three elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.transform_point`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 181.
    """
    x, p, R = _vec(x, 3, "x"), _vec(p, 3, "p"), _mat(R, 3, 3, "R")
    return p + R @ x


def interpolate(p1: CasadiLike, R1: CasadiLike, p2: CasadiLike, R2: CasadiLike, t: CasadiLike) -> tuple[Casadi, Casadi]:
    """Interpolated pose between two poses: linear in the position, spherical linear in the rotation.

    Parameters
    ----------
    p1, p2 : SX, MX, DM or sequence
        Positions, three elements [m].
    R1, R2 : SX, MX, DM or nested sequence
        3x3 rotation matrices from the body to the world frame.
    t : SX, MX, DM or float
        Scalar interpolation parameter; 0 gives the first pose, 1 the second.

    Returns
    -------
    p, R : SX, MX or DM
        A column of three elements and a 3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.interpolate`; no batch form and a scalar ``t``. The slerp
    of the quaternions has a twin in `more_transformations.casadi.quaternion.slerp`, so there is no
    exception to the rule that every function has a graph form.

    References
    ----------
    .. [1] Shoemake (1985), sec. 3.3, p. 248.
    """
    p1, p2 = _vec(p1, 3, "p1"), _vec(p2, 3, "p2")
    R1, R2 = _mat(R1, 3, 3, "R1"), _mat(R2, 3, 3, "R2")
    t = _scalar(t, "t")
    q = _quaternion.slerp(_quaternion.from_R_bn(R1), _quaternion.from_R_bn(R2), t)
    return p1 + t * (p2 - p1), _quaternion.R_bn(q)


def _coefficients(theta2: Casadi) -> tuple[Casadi, Casadi, Casadi]:
    """``a = (1 - cos t) / t^2``, ``b = (t - sin t) / t^3`` and ``c = 1 / t^2 - cot(t / 2) / (2 t)`` for ``t^2 = theta2``."""
    small = theta2 < _SMALL * _SMALL
    t2 = ca.if_else(small, 1.0, theta2)  # a harmless value where the series is used
    t = ca.sqrt(t2)
    a = (1.0 - ca.cos(t)) / t2
    b = (t - ca.sin(t)) / (t2 * t)
    c = 1.0 / t2 - ca.cos(0.5 * t) / (2.0 * t * ca.sin(0.5 * t))
    x = theta2
    a_s = 1 / 2 - x / 24 + x**2 / 720 - x**3 / 40320
    b_s = 1 / 6 - x / 120 + x**2 / 5040 - x**3 / 362880
    c_s = 1 / 12 + x / 720 + x**2 / 30240 + x**3 / 1209600
    return ca.if_else(small, a_s, a), ca.if_else(small, b_s, b), ca.if_else(small, c_s, c)


def exp(xi: CasadiLike) -> tuple[Casadi, Casadi]:
    """Pose of a tangent vector, the exponential map of SE(3).

    Parameters
    ----------
    xi : SX, MX, DM or sequence
        Tangent vector ``[rho; phi]``, six elements: translation ``rho`` [m] and rotation vector ``phi`` [rad].

    Returns
    -------
    p, R : SX, MX or DM
        ``p = V(phi) rho`` as a column of three elements and ``R = Exp(phi)`` as a 3x3 matrix.

    Raises
    ------
    ValueError
        If ``xi`` does not have six elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.exp`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eqs. 172 and 174.
    """
    xi = _vec(xi, 6, "xi")
    rho, phi = xi[0:3], xi[3:6]
    K = skew(phi)
    a, b, _ = _coefficients(ca.dot(phi, phi))
    V = ca.DM.eye(3) + a * K + b * (K @ K)
    return V @ rho, _rotations.from_rotation_vector(phi)


def log(p: CasadiLike, R: CasadiLike) -> Casadi:
    """Tangent vector of a pose, the logarithmic map of SE(3), the inverse of `exp`.

    Parameters
    ----------
    p : SX, MX, DM or sequence
        Position, three elements [m].
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix from the body to the world frame.

    Returns
    -------
    SX, MX or DM
        Column ``[rho; phi]`` of six elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.log`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eqs. 135, 145-146, 173 and 174.
    """
    p, R = _vec(p, 3, "p"), _mat(R, 3, 3, "R")
    phi = _rotations.to_rotation_vector(R)
    K = skew(phi)
    _, _, c = _coefficients(ca.dot(phi, phi))
    V_inv = ca.DM.eye(3) - 0.5 * K + c * (K @ K)
    return ca.vertcat(V_inv @ p, phi)


def to_matrix(p: CasadiLike, R: CasadiLike) -> Casadi:
    """Homogeneous matrix of a pose, ``[[R, p], [0, 1]]``.

    Parameters
    ----------
    p : SX, MX, DM or sequence
        Position, three elements [m].
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix from the body to the world frame.

    Returns
    -------
    SX, MX or DM
        4x4 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.to_matrix`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 168 (p. 16).
    """
    p, R = _vec(p, 3, "p"), _mat(R, 3, 3, "R")
    return ca.vertcat(ca.horzcat(R, p), ca.horzcat(ca.DM.zeros(1, 3), ca.DM.ones(1, 1)))


def from_matrix(T: CasadiLike) -> tuple[Casadi, Casadi]:
    """Pose of a homogeneous matrix, the inverse of `to_matrix`.

    Parameters
    ----------
    T : SX, MX, DM or nested sequence
        4x4 homogeneous matrix ``[[R, p], [0, 1]]``.

    Returns
    -------
    p, R : SX, MX or DM
        A column of three elements and a 3x3 matrix.

    Raises
    ------
    ValueError
        If ``T`` is not 4x4. For a numeric ``T`` (``DM`` or numbers) also if the last row or the 3x3 block holds a
        NaN or an infinity, if the last row differs from
        ``[0, 0, 0, 1]`` by more than 1e-12 or the 3x3 block is not a rotation matrix (an entry of
        ``R^T R - I`` or ``det R - 1`` above 1e-9).
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.from_matrix`; no batch form. A graph cannot raise on a value, so the
    last row and the rotation block are checked only for a numeric ``T``; a symbolic ``T`` is split into its
    blocks without a check.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 168 (p. 16).
    """
    T = _mat(T, 4, 4, "T")
    R = T[0:3, 0:3]
    if isinstance(T, ca.DM):
        if not float(ca.mmin(ca.lt(ca.fabs(ca.vertcat(T[3, :].T, ca.vec(R))), ca.inf))):  # a NaN or infinity
            raise ValueError("The last row and the rotation block of T must be finite")
        if not float(ca.mmax(ca.fabs(T[3, :] - ca.DM([[0.0, 0.0, 0.0, 1.0]])))) <= _ROW_TOL:
            raise ValueError("The last row of T must be [0, 0, 0, 1]")
        orthonormal = float(ca.mmax(ca.fabs(R.T @ R - ca.DM.eye(3)))) <= _ROTATION_TOL
        if not (orthonormal and abs(float(ca.det(R)) - 1.0) <= _ROTATION_TOL):  # a NaN fails both
            raise ValueError("The upper left 3 x 3 block of T is not a rotation matrix")
    return T[0:3, 3], R


def adjoint(p: CasadiLike, R: CasadiLike) -> Casadi:
    """Adjoint matrix of a pose, ``[[R, [p]x R], [0, R]]``, for twists ordered ``[v; omega]``.

    Parameters
    ----------
    p : SX, MX, DM or sequence
        Position, three elements [m].
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix from the body to the world frame.

    Returns
    -------
    SX, MX or DM
        6x6 matrix. For wrenches ``[f; m]`` use ``adjoint(*invert(p, R)).T``.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.pose.adjoint`; no batch form.

    References
    ----------
    .. [1] Sola, Deray and Atchuthan (2018), eq. 175 and Example 6 (p. 7).
    """
    p, R = _vec(p, 3, "p"), _mat(R, 3, 3, "R")
    SR = skew(p) @ R  # (Sola et al. 2018, eq. 175)
    return ca.vertcat(ca.horzcat(R, SR), ca.horzcat(ca.DM.zeros(3, 3), R))


class Pose:
    """Namespace of the functions of `more_transformations.casadi.pose`."""

    compose = staticmethod(compose)
    invert = staticmethod(invert)
    transform_point = staticmethod(transform_point)
    interpolate = staticmethod(interpolate)
    exp = staticmethod(exp)
    log = staticmethod(log)
    to_matrix = staticmethod(to_matrix)
    from_matrix = staticmethod(from_matrix)
    adjoint = staticmethod(adjoint)
