"""CasADi form of `more_transformations.euler`: ZYX Euler angles, BODY (FRD) and NED.

Same names and signatures as the NumPy module, for one attitude at a time.
Value-dependent branches (gimbal lock, small-angle series, the singularity
clamp of ``T_euler``) are ``ca.if_else`` choosing the branch the NumPy twin
chooses, with a safe denominator in the branch not taken so that derivatives
stay finite. See the NumPy module for the equations and the references.

Differences from the NumPy twin: no batch forms; ``integrate_R_bn`` re-orthonormalises with
one Newton-Schulz step and has no SVD projection, and does not use ``step``.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.2.1, eqs. 2.11-2.40, pp. 21-26;
   section 2.2.4, eqs. 2.77-2.80, p. 33.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi import rotations as _rotations
from more_transformations.casadi.rotations import skew
from more_transformations.casadi.utils import _mat, _non_negative_integer, _scalar, _vec, _wrap_pm_pi

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = [
    "R_bn",
    "R_nb",
    "R_bn_row3",
    "from_R_bn",
    "body_to_ned",
    "ned_to_body",
    "T_euler",
    "T_euler_inv",
    "J_body_to_eta",
    "J_eta_to_body",
    "eta_dot",
    "nu_from_eta_dot",
    "R_bn_dot",
    "integrate_R_bn",
    "R_bn_jacobian",
    "R_nb_jacobian",
    "T_euler_jacobian",
    "relative_velocity",
]

_GIMBAL_TOL = 1.4901161193847656e-08  # sqrt(machine epsilon), as the NumPy layer


def _angles(eta: CasadiLike) -> tuple[Casadi, Casadi, Casadi]:
    """(phi, theta, psi) from the pose ``eta = [x, y, z, phi, theta, psi]``."""
    eta = _vec(eta, 6, "eta")
    return eta[3], eta[4], eta[5]


def R_bn(phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """BODY to NED rotation ``R = Rz(psi) Ry(theta) Rx(phi)``.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.R_bn`; no batch form. Fossen (2011),
    eq. 2.18, p. 22.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22.

    Examples
    --------
    >>> from more_transformations.casadi import euler
    >>> float(euler.R_bn(0.0, 0.0, 0.0)[0, 0])
    1.0
    """
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    cphi, sphi = ca.cos(phi), ca.sin(phi)
    cth, sth = ca.cos(theta), ca.sin(theta)
    cpsi, spsi = ca.cos(psi), ca.sin(psi)
    return ca.vertcat(  # (Fossen 2011, eq. 2.18, p. 22)
        ca.horzcat(cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth),
        ca.horzcat(spsi * cth, cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi),
        ca.horzcat(-sth, cth * sphi, cth * cphi),
    )


def R_nb(phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """NED to BODY rotation, ``R_bn^T``.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.R_nb`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.17, p. 22.
    """
    return R_bn(phi, theta, psi).T  # (Fossen 2011, eq. 2.17)


def R_bn_row3(phi: CasadiLike, theta: CasadiLike) -> Casadi:
    """Third row of ``R_bn``, ``[-sin(theta), cos(theta) sin(phi), cos(theta) cos(phi)]``.

    Parameters
    ----------
    phi, theta : SX, MX, DM or float
        Roll, pitch [rad].

    Returns
    -------
    SX, MX or DM
        1x3 row; it does not depend on the yaw.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.R_bn_row3`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22.
    """
    phi, theta = _scalar(phi, "phi"), _scalar(theta, "theta")
    cth = ca.cos(theta)
    return ca.horzcat(-ca.sin(theta), cth * ca.sin(phi), cth * ca.cos(phi))  # (Fossen 2011, eq. 2.18)


def from_R_bn(R: CasadiLike) -> tuple[Casadi, Casadi, Casadi]:
    """Euler angles of a BODY to NED rotation matrix.

    Near ``theta = +-90 deg`` (``cos(theta) <= sqrt(eps)``) ``phi = 0`` and
    ``psi = atan2(-R[0, 1], R[1, 1])``.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix.

    Returns
    -------
    phi, theta, psi : SX, MX or DM
        Angles [rad]; ``phi`` and ``psi`` in (-pi, pi].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.from_R_bn`. The gimbal branch is an
    ``if_else``. Fossen (2011), eqs. 2.78-2.80, p. 33.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.3, eqs. 2.77-2.81, p. 33.

    Examples
    --------
    >>> from more_transformations.casadi import euler
    >>> phi, theta, psi = euler.from_R_bn(euler.R_bn(0.1, 0.2, 0.3))
    >>> round(float(psi), 12)
    0.3
    """
    R = _mat(R, 3, 3, "R")
    c = ca.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2)  # cos(theta) from eq. 2.77
    theta = ca.atan2(-R[2, 0], c)  # (eq. 2.79)
    regular = c > _GIMBAL_TOL
    phi = ca.if_else(regular, _wrap_pm_pi(ca.atan2(R[2, 1], R[2, 2])), 0.0)  # (eq. 2.78)
    psi = ca.if_else(
        regular,
        _wrap_pm_pi(ca.atan2(R[1, 0], R[0, 0])),
        _wrap_pm_pi(ca.atan2(-R[0, 1], R[1, 1])),
    )  # (eq. 2.80; eq. 2.18 with phi = 0)
    return phi, theta, psi


def body_to_ned(v: CasadiLike, phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Rotate a BODY vector into NED, ``R_bn v``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements.
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.body_to_ned`. Fossen (2011), eq. 2.20, p. 24.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.20, 2.24, p. 24.
    """
    return R_bn(phi, theta, psi) @ _vec(v, 3, "v")


def ned_to_body(v: CasadiLike, phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Rotate a NED vector into BODY, ``R_nb v``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements.
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.ned_to_body`.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.17, 2.24, pp. 22-24.
    """
    return R_nb(phi, theta, psi) @ _vec(v, 3, "v")


def T_euler(phi: CasadiLike, theta: CasadiLike) -> Casadi:
    """Map from the BODY angular velocity to the Euler rates, ``T(phi, theta)``.

    Parameters
    ----------
    phi, theta : SX, MX, DM or float
        Roll, pitch [rad].

    Returns
    -------
    SX, MX or DM
        3x3 matrix. At ``theta = +-90 deg`` ``|cos(theta)|`` is clamped to
        ``1e-12``, so the entries are of order ``1e12``.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.T_euler`; no batch form. Fossen
    (2011), eq. 2.28, p. 25.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.28, p. 25.
    """
    phi, theta = _scalar(phi, "phi"), _scalar(theta, "theta")
    sphi, cphi = ca.sin(phi), ca.cos(phi)
    sth, cth = ca.sin(theta), ca.cos(theta)
    cths = ca.if_else(ca.fabs(cth) > 1e-12, cth, ca.if_else(cth < 0, -1e-12, 1e-12))  # clamp at the singularity
    tth = sth / cths  # tan(theta)
    return ca.vertcat(  # (Fossen 2011, eq. 2.28, p. 25)
        ca.horzcat(1.0, sphi * tth, cphi * tth),
        ca.horzcat(0.0, cphi, -sphi),
        ca.horzcat(0.0, sphi / cths, cphi / cths),
    )


def T_euler_inv(phi: CasadiLike, theta: CasadiLike) -> Casadi:
    """Map from the Euler rates to the BODY angular velocity, ``T(phi, theta)^-1``.

    Parameters
    ----------
    phi, theta : SX, MX, DM or float
        Roll, pitch [rad].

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
    Twin of `more_transformations.euler.T_euler_inv`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.27-2.28, p. 25.
    """
    phi, theta = _scalar(phi, "phi"), _scalar(theta, "theta")
    sphi, cphi = ca.sin(phi), ca.cos(phi)
    sth, cth = ca.sin(theta), ca.cos(theta)
    return ca.vertcat(  # (Fossen 2011, eq. 2.28, p. 25)
        ca.horzcat(1.0, 0.0, -sth),
        ca.horzcat(0.0, cphi, cth * sphi),
        ca.horzcat(0.0, -sphi, cth * cphi),
    )


def J_body_to_eta(phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """6x6 kinematic Jacobian ``J = diag(R_bn, T)``, ``eta_dot = J nu``.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.J_body_to_eta`. Fossen (2011), eq.
    2.40, p. 26.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26.
    """
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    return ca.diagcat(R_bn(phi, theta, psi), T_euler(phi, theta))


def J_eta_to_body(phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """6x6 inverse Jacobian ``J^-1 = diag(R_nb, T^-1)``, ``nu = J^-1 eta_dot``.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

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
    Twin of `more_transformations.euler.J_eta_to_body`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26, inverse form (eqs. 2.24, 2.27).
    """
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    return ca.diagcat(R_nb(phi, theta, psi), T_euler_inv(phi, theta))


def eta_dot(eta: CasadiLike, nu: CasadiLike) -> Casadi:
    """Pose rates from the BODY twist, ``J(eta) nu``.

    Parameters
    ----------
    eta : SX, MX, DM or sequence
        Pose ``[x, y, z, phi, theta, psi]``.
    nu : SX, MX, DM or sequence
        BODY twist, six elements.

    Returns
    -------
    SX, MX or DM
        Column of six elements.

    Raises
    ------
    ValueError
        If ``eta`` does not have 6 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.eta_dot`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26.
    """
    phi, theta, psi = _angles(eta)
    return J_body_to_eta(phi, theta, psi) @ _vec(nu, 6, "nu")  # (Fossen 2011, eq. 2.40, p. 26)


def nu_from_eta_dot(eta: CasadiLike, eta_dot: CasadiLike) -> Casadi:
    """BODY twist from the pose rates, ``J(eta)^-1 eta_dot``.

    Parameters
    ----------
    eta : SX, MX, DM or sequence
        Pose ``[x, y, z, phi, theta, psi]``.
    eta_dot : SX, MX, DM or sequence
        Pose rates, six elements.

    Returns
    -------
    SX, MX or DM
        Column of six elements.

    Raises
    ------
    ValueError
        If ``eta`` does not have 6 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.nu_from_eta_dot`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.40, p. 26, inverse form (eqs. 2.24, 2.27, pp. 24-25).
    """
    phi, theta, psi = _angles(eta)
    return J_eta_to_body(phi, theta, psi) @ _vec(eta_dot, 6, "eta_dot")  # (Fossen 2011, eqs. 2.24, 2.27)


def R_bn_dot(eta: CasadiLike, nu: CasadiLike) -> Casadi:
    """Time derivative of ``R_bn``, ``R_bn S(omega)``.

    Parameters
    ----------
    eta : SX, MX, DM or sequence
        Pose ``[x, y, z, phi, theta, psi]``.
    nu : SX, MX, DM or sequence
        BODY twist, six elements; the angular rate is ``nu[3:6]``.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If ``eta`` does not have 6 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.R_bn_dot`. Fossen (2011), eq. 2.33, p. 25.

    References
    ----------
    .. [1] Fossen (2011), Theorem 2.2, eq. 2.33, p. 25.
    """
    phi, theta, psi = _angles(eta)
    nu = _vec(nu, 6, "nu")
    return R_bn(phi, theta, psi) @ skew(nu[3:6])


def integrate_R_bn(
    R: CasadiLike, nu: CasadiLike, dt: CasadiLike, *, step: int | None = None
) -> Casadi:
    """One step of the rotation kinematics, ``R exp([omega dt]x)``, re-orthonormalised.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 BODY to NED rotation.
    nu : SX, MX, DM or sequence
        Angular rate (three elements) or a twist (six elements; the last three
        are used) [rad/s].
    dt : SX, MX, DM or float
        Step [s].
    step
        Accepted for the signature of the NumPy twin; not used.

    Returns
    -------
    SX, MX or DM
        3x3 matrix.

    Raises
    ------
    ValueError
        If ``nu`` has neither 3 nor 6 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.integrate_R_bn`. Fossen (2011), eq.
    2.36, p. 26.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.36-2.39, p. 26.
    """
    nu = _vec(nu, (3, 6), "nu")
    if step is not None:
        _non_negative_integer(step, "step")
    omega = nu[3:6] if nu.shape[0] == 6 else nu
    R_next = _mat(R, 3, 3, "R") @ _rotations.from_rotation_vector(omega * _scalar(dt, "dt"))  # (Fossen 2011, eqs. 2.36-2.39, p. 26)
    return _rotations._newton_schulz(R_next)



def R_bn_jacobian(v: CasadiLike, phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Jacobian of the rotated vector ``R_bn v`` with respect to the Euler angles.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Vector in BODY, three elements.
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch and yaw [rad].

    Returns
    -------
    SX, MX or DM
        3x3 matrix; column ``j`` is the derivative with respect to the ``j``-th angle.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.R_bn_jacobian`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22, and Theorem 2.2, eq. 2.33, p. 25.
    """
    v = _vec(v, 3, "v")
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    Rx, Ry, Rz = _rotations.Rx(phi), _rotations.Ry(theta), _rotations.Rz(psi)
    S1, S2, S3 = (skew(e) for e in (ca.DM([1, 0, 0]), ca.DM([0, 1, 0]), ca.DM([0, 0, 1])))
    return ca.horzcat(Rz @ Ry @ S1 @ Rx @ v, Rz @ S2 @ Ry @ Rx @ v, S3 @ Rz @ Ry @ Rx @ v)


def R_nb_jacobian(v: CasadiLike, phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Jacobian of the rotated vector ``R_bn^T v`` with respect to the Euler angles.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Vector in NED, three elements.
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch and yaw [rad].

    Returns
    -------
    SX, MX or DM
        3x3 matrix; column ``j`` is the derivative with respect to the ``j``-th angle.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.R_nb_jacobian`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.17, p. 22, and Theorem 2.2, eq. 2.33, p. 25.
    """
    v = _vec(v, 3, "v")
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    Rxt, Ryt, Rzt = _rotations.Rx(phi).T, _rotations.Ry(theta).T, _rotations.Rz(psi).T
    S1, S2, S3 = (skew(e) for e in (ca.DM([1, 0, 0]), ca.DM([0, 1, 0]), ca.DM([0, 0, 1])))
    return ca.horzcat(-S1 @ Rxt @ Ryt @ Rzt @ v, -Rxt @ S2 @ Ryt @ Rzt @ v, -Rxt @ Ryt @ S3 @ Rzt @ v)


def T_euler_jacobian(omega: CasadiLike, phi: CasadiLike, theta: CasadiLike) -> Casadi:
    """Jacobian of the Euler rates ``T(Theta) omega`` with respect to the Euler angles.

    Parameters
    ----------
    omega : SX, MX, DM or sequence
        BODY angular velocity, three elements [rad/s].
    phi, theta : SX, MX, DM or float
        Roll and pitch [rad].

    Returns
    -------
    SX, MX or DM
        3x3 matrix; the ``psi`` column is zero. ``|cos(theta)|`` is clamped at ``1e-12`` as in `T_euler`.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.T_euler_jacobian`; no batch form. Inside the clamp band the derivative is
    that of the clamped expression, as in the NumPy function.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.28, p. 25.
    """
    omega = _vec(omega, 3, "omega")
    phi, theta = _scalar(phi, "phi"), _scalar(theta, "theta")
    sp, cp, st = ca.sin(phi), ca.cos(phi), ca.sin(theta)
    c0 = ca.cos(theta)
    inside = ca.fabs(c0) > 1e-12  # outside the guard band: the plain cosine
    c = ca.if_else(inside, c0, ca.if_else(c0 < 0, -1e-12, 1e-12))  # the clamp of T_euler
    t = st / c
    dT_phi = ca.vertcat(
        ca.horzcat(0.0, cp * t, -sp * t), ca.horzcat(0.0, -sp, -cp), ca.horzcat(0.0, cp / c, -sp / c)
    )
    dT_theta = ca.vertcat(
        # in the band c is a constant: d tan(theta) / d theta = cos(theta) / c and d (1 / c) / d theta = 0
        ca.horzcat(0.0, ca.if_else(inside, sp / c**2, sp * c0 / c), ca.if_else(inside, cp / c**2, cp * c0 / c)),
        ca.horzcat(0.0, 0.0, 0.0),
        ca.horzcat(0.0, ca.if_else(inside, sp * t / c, 0.0), ca.if_else(inside, cp * t / c, 0.0)),
    )
    return ca.horzcat(dT_phi @ omega, dT_theta @ omega, ca.DM.zeros(3, 1))


def relative_velocity(nu: CasadiLike, v_c: CasadiLike, phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Velocity relative to the water: the BODY twist minus the current in BODY.

    Parameters
    ----------
    nu : SX, MX, DM or sequence
        BODY twist, six elements.
    v_c : SX, MX, DM or sequence
        Current velocity in NED, three elements [m/s].
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch and yaw [rad].

    Returns
    -------
    SX, MX or DM
        Column ``nu - [R_bn^T v_c; 0]``.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.euler.relative_velocity`; no batch form.

    References
    ----------
    .. [1] Fossen (2021), the relative velocity ``nu_r = nu - nu_c`` (no equation number).
    """
    nu, v_c = _vec(nu, 6, "nu"), _vec(v_c, 3, "v_c")
    return nu - ca.vertcat(R_nb(phi, theta, psi) @ v_c, ca.DM.zeros(3, 1))


class Euler:
    """Namespace of the functions of `more_transformations.casadi.euler`."""

    R_bn = staticmethod(R_bn)
    R_nb = staticmethod(R_nb)
    R_bn_row3 = staticmethod(R_bn_row3)
    from_R_bn = staticmethod(from_R_bn)
    body_to_ned = staticmethod(body_to_ned)
    ned_to_body = staticmethod(ned_to_body)
    T_euler = staticmethod(T_euler)
    T_euler_inv = staticmethod(T_euler_inv)
    J_body_to_eta = staticmethod(J_body_to_eta)
    J_eta_to_body = staticmethod(J_eta_to_body)
    eta_dot = staticmethod(eta_dot)
    nu_from_eta_dot = staticmethod(nu_from_eta_dot)
    R_bn_dot = staticmethod(R_bn_dot)
    integrate_R_bn = staticmethod(integrate_R_bn)
    R_bn_jacobian = staticmethod(R_bn_jacobian)
    R_nb_jacobian = staticmethod(R_nb_jacobian)
    T_euler_jacobian = staticmethod(T_euler_jacobian)
    relative_velocity = staticmethod(relative_velocity)
