"""CasADi form of `more_transformations.rotations`.

Same names and signatures as the NumPy module; ``vex`` accepts ``tol`` and
does not use it. ``normalize`` does one Newton-Schulz step and has no SVD projection (``step``,
``every`` and ``tol`` are accepted and not used). See the NumPy module for the equations and the references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.10, 2.15, pp. 20-22; eq. 3.24, p. 49.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.utils import (
    _tolerance,
    _mat,
    _non_negative_integer,
    _positive_integer,
    _scalar,
    _vec,
)

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = [
    "Rx",
    "Ry",
    "Rz",
    "skew",
    "vex",
    "H_matrix",
    "from_rotation_vector",
    "to_rotation_vector",
    "angle_axis",
    "normalize",
]


def Rx(a: CasadiLike) -> Casadi:
    """Elementary rotation about the x axis.

    Parameters
    ----------
    a : SX, MX, DM or float
        Angle [rad], a scalar.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.Rx`; no batch form (map the
    function instead). Fossen (2011), eq. 2.15, p. 22.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.

    Examples
    --------
    >>> from more_transformations.casadi import rotations
    >>> rotations.Rx(0.0).shape
    (3, 3)
    """
    a = _scalar(a, "a")
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(  # (Fossen 2011, eq. 2.15, p. 22)
        ca.horzcat(1.0, 0.0, 0.0),
        ca.horzcat(0.0, c, -s),
        ca.horzcat(0.0, s, c),
    )


def Ry(a: CasadiLike) -> Casadi:
    """Elementary rotation about the y axis.

    Parameters
    ----------
    a : SX, MX, DM or float
        Angle [rad], a scalar.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.Ry`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.
    """
    a = _scalar(a, "a")
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(  # (Fossen 2011, eq. 2.15, p. 22)
        ca.horzcat(c, 0.0, s),
        ca.horzcat(0.0, 1.0, 0.0),
        ca.horzcat(-s, 0.0, c),
    )


def Rz(a: CasadiLike) -> Casadi:
    """Elementary rotation about the z axis.

    Parameters
    ----------
    a : SX, MX, DM or float
        Angle [rad], a scalar.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.Rz`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.15, p. 22.
    """
    a = _scalar(a, "a")
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(  # (Fossen 2011, eq. 2.15, p. 22)
        ca.horzcat(c, -s, 0.0),
        ca.horzcat(s, c, 0.0),
        ca.horzcat(0.0, 0.0, 1.0),
    )


def skew(v: CasadiLike) -> Casadi:
    """Skew-symmetric matrix ``S(v)`` with ``S(v) a = v x a``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.skew`. Fossen (2011), eq. 2.10, p. 20.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.10, p. 20.
    """
    v = _vec(v, 3, "v")
    return ca.vertcat(  # (Fossen 2011, eq. 2.10, p. 20)
        ca.horzcat(0.0, -v[2], v[1]),
        ca.horzcat(v[2], 0.0, -v[0]),
        ca.horzcat(-v[1], v[0], 0.0),
    )


def vex(S: CasadiLike, *, tol: float = 1e-9) -> Casadi:
    """Vector ``v`` of a skew-symmetric matrix ``S = [v]x``.

    Parameters
    ----------
    S : SX, MX, DM or nested sequence
        3x3 matrix.
    tol : float, optional
        Accepted for the signature of the NumPy twin, finite and >= 0; not used otherwise.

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
    Twin of `more_transformations.rotations.vex`. Difference: skew-symmetry
    is not checked, because a graph cannot raise.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.10, p. 20 (inverse map).
    """
    S = _mat(S, 3, 3, "S")
    _tolerance(tol, "tol")
    return ca.vertcat(S[2, 1], S[0, 2], S[1, 0])


def H_matrix(r: CasadiLike) -> Casadi:
    """6x6 matrix ``H(r) = [[I, S(r)^T], [0, I]]`` of the lever arm ``r``.

    Parameters
    ----------
    r : SX, MX, DM or sequence
        Lever arm, three elements [m].

    Returns
    -------
    SX, MX or DM
        6x6 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.H_matrix`. Fossen (2011), eq. 3.24, p. 49.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.24, p. 49.
    """
    S = skew(r)
    return ca.vertcat(  # (Fossen 2011, eq. 3.24, p. 49)
        ca.horzcat(ca.DM.eye(3), S.T),
        ca.horzcat(ca.DM.zeros(3, 3), ca.DM.eye(3)),
    )


def from_rotation_vector(phi: CasadiLike) -> Casadi:
    """Rotation matrix ``exp([omega dt]x)`` by Rodrigues' formula.

    A second-order Taylor expansion is used when ``|omega dt|^2 < 1e-24``.

    Parameters
    ----------
    phi : SX, MX, DM or sequence
        Rotation vector, three elements [rad].

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.from_rotation_vector`. Fossen (2011), eq. 2.12, p. 21.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.12, p. 21.
    """
    w = _vec(phi, 3, "phi")
    th2 = ca.dot(w, w)
    small = th2 < 1e-24  # guard against 0/0 in sin(t)/t
    th2_safe = ca.if_else(small, 1.0, th2)
    th = ca.sqrt(th2_safe)
    K = skew(w)
    I3 = ca.DM.eye(3)
    taylor = I3 + K + 0.5 * (K @ K)
    rodrigues = I3 + (ca.sin(th) / th) * K + ((1 - ca.cos(th)) / th2_safe) * (K @ K)
    return ca.if_else(small, taylor, rodrigues)


def to_rotation_vector(R: CasadiLike) -> Casadi:
    """Rotation vector ``w`` with ``from_rotation_vector(w) = R``.

    Computed from the Shepperd quaternion; ``w = 2 eps`` when ``|eps|^2 < 1e-24``.
    ``|eps|`` is taken as the square root of a protected sum so that the
    derivative stays finite at the identity.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix.

    Returns
    -------
    SX, MX or DM
        Column of three elements [rad].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.to_rotation_vector`. Fossen (2011), Algorithm
    2.2, p. 32 and eqs. 2.51-2.53, p. 28.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.1 and eqs. 2.51-2.53, pp. 21, 28.
    """
    from more_transformations.casadi import quaternion

    q = quaternion.from_R_bn(R)
    eta, eps = q[0], q[1:4]
    n2 = ca.dot(eps, eps)
    small = n2 < 1e-24
    n_safe = ca.sqrt(ca.if_else(small, 1.0, n2))
    theta = 2.0 * ca.atan2(n_safe, eta)
    return ca.if_else(small, 2.0 * eps, theta * eps / n_safe)


def angle_axis(R: CasadiLike) -> tuple[Casadi, Casadi]:
    """Angle and unit axis of a rotation matrix.

    The axis is ``[1, 0, 0]`` when the angle is below ``1e-12``.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix.

    Returns
    -------
    theta, axis : SX, MX or DM
        Angle [rad] and the axis (column of three elements).

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.angle_axis`. Difference: below the
    threshold ``theta`` is returned as 0 (NumPy gives the norm, below
    ``1e-12``), because the norm has no derivative at 0. Fossen (2011),
    Theorem 2.1, eq. 2.11, p. 21.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.1, eq. 2.11, p. 21.
    """
    w = to_rotation_vector(R)
    th2 = ca.dot(w, w)
    small = th2 < 1e-24
    th_safe = ca.sqrt(ca.if_else(small, 1.0, th2))
    theta = ca.if_else(small, 0.0, th_safe)
    axis = ca.if_else(small, ca.DM([1.0, 0.0, 0.0]), w / th_safe)
    return theta, axis


def _newton_schulz(R: CasadiLike, iterations: int = 1) -> Casadi:
    R = _mat(R, 3, 3, "R")
    for _ in range(iterations):
        R = 0.5 * R @ (3 * ca.DM.eye(3) - R.T @ R)
    return R


def normalize(
    R: CasadiLike, *, step: int | None = None, every: int = 50, tol: float = 1e-6
) -> Casadi:
    """Re-orthonormalise a rotation matrix by one Newton-Schulz step.

    ``R (3 I - R^T R) / 2``.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 matrix.
    step, every, tol
        Accepted for the signature of the NumPy twin; not used.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rotations.normalize`. Difference: there is no
    SVD projection (it depends on values). For a matrix within about ``1e-6``
    of SO(3) both agree to rounding.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.6-2.7, p. 20.
    """
    if step is not None:
        _non_negative_integer(step, "step")
    _positive_integer(every, "every")
    _tolerance(tol, "tol")
    return _newton_schulz(R)


class Rotations:
    """Namespace of the functions of `more_transformations.casadi.rotations`."""

    Rx = staticmethod(Rx)
    Ry = staticmethod(Ry)
    Rz = staticmethod(Rz)
    skew = staticmethod(skew)
    vex = staticmethod(vex)
    H_matrix = staticmethod(H_matrix)
    from_rotation_vector = staticmethod(from_rotation_vector)
    to_rotation_vector = staticmethod(to_rotation_vector)
    angle_axis = staticmethod(angle_axis)
    normalize = staticmethod(normalize)
