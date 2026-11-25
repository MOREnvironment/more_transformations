"""CasADi form of `more_transformations.quaternion`: unit quaternions ``(w, x, y, z)``.

Same names and signatures as the NumPy module, for one quaternion at a time,
except that ``mean`` has no graph form (it needs an eigen-decomposition).
Value-dependent branches (Shepperd's four extractions, the ``w >= 0`` sign,
antiparallel vectors, near-identical slerp) are ``ca.if_else`` choosing the
branch the NumPy twin chooses, with a safe denominator in the branch not
taken. See the NumPy module for the equations and the references.

Differences from the NumPy twin: zero-norm quaternions do not raise;
``slerp`` takes a scalar ``t``.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.51-2.73 and Algorithms 2.1-2.2,
   pp. 28-32; eq. 11.278, p. 338.
.. [2] Sola, J. (2017). Quaternion kinematics for the error-state Kalman
   filter. arXiv:1711.02508. Eqs. 101, 105-106, pp. 22-23.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.rotations import skew
from more_transformations.casadi.utils import _finite_scalar, _mat, _scalar, _vec

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = [
    "normalize",
    "conjugate",
    "multiply",
    "between_vectors",
    "R_bn",
    "R_nb",
    "from_R_bn",
    "from_euler",
    "to_euler",
    "body_to_ned",
    "ned_to_body",
    "T_quat",
    "q_dot",
    "integrate",
    "from_rotation_vector",
    "to_rotation_vector",
    "from_double_gibbs",
    "to_double_gibbs",
    "slerp",
    "J_body_to_eta",
    "J_eta_to_body",
    "eta_dot",
    "nu_from_eta_dot",
    "normalization_feedback",
    "to_xyzw",
    "from_xyzw",
    "angle_between",
    "error",
    "omega_matrix",
]


def _quaternion_of(eta: CasadiLike) -> Casadi:
    """The quaternion of a pose ``(x, y, z, w, x, y, z)`` or of a bare ``(w, x, y, z)``."""
    eta = _vec(eta, (7, 4), "eta")  # (x, y, z, w, x, y, z) or (w, x, y, z)
    return eta[3:7] if eta.shape[0] == 7 else eta


def normalize(q: CasadiLike) -> Casadi:
    """Unit quaternion ``q / |q|``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements ``(w, x, y, z)``.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.normalize`; a zero norm does not
    raise. Fossen (2011), Algorithm 2.1, step 3, p. 31.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.1, step 3, p. 31.

    Examples
    --------
    >>> from more_transformations.casadi import quaternion
    >>> [float(x) for x in quaternion.normalize([2.0, 0.0, 0.0, 0.0]).nz]
    [1.0, 0.0, 0.0, 0.0]
    """
    q = _vec(q, 4, "q")
    return q / ca.norm_2(q)


def conjugate(q: CasadiLike) -> Casadi:
    """Conjugate ``(w, -x, -y, -z)``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.conjugate`.

    References
    ----------
    .. [1] Fossen (2011), p. 338.
    """
    q = _vec(q, 4, "q")
    return ca.vertcat(q[0], -q[1], -q[2], -q[3])


def multiply(q1: CasadiLike, q2: CasadiLike) -> Casadi:
    """Hamilton product ``q1 (x) q2``.

    Parameters
    ----------
    q1, q2 : SX, MX, DM or sequence
        Four elements each.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.multiply`. Fossen (2011), eq.
    11.278, p. 338.

    References
    ----------
    .. [1] Fossen (2011), eq. 11.278, p. 338.
    """
    q1, q2 = _vec(q1, 4, "q1"), _vec(q2, 4, "q2")
    eta1, eps1 = q1[0], q1[1:4]
    eta2, eps2 = q2[0], q2[1:4]
    eta = eta1 * eta2 - ca.dot(eps1, eps2)
    eps = eta1 * eps2 + eta2 * eps1 + skew(eps1) @ eps2
    return ca.vertcat(eta, eps)


def between_vectors(a: CasadiLike, b: CasadiLike) -> Casadi:
    """Shortest-arc unit quaternion ``q`` with ``R(q) a_hat = b_hat``.

    For antiparallel vectors (``1 + a.b < 1e-14``) a rotation by pi about an
    axis orthogonal to ``a``, chosen as in the NumPy twin.

    Parameters
    ----------
    a, b : SX, MX, DM or sequence
        Three elements each, not zero.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.between_vectors`; zero vectors do
    not raise.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.51-2.52, p. 28.
    """
    a, b = _vec(a, 3, "a"), _vec(b, 3, "b")
    a = a / ca.norm_2(a)
    b = b / ca.norm_2(b)
    d = ca.dot(a, b)
    antiparallel = 1.0 + d < 1e-14

    axis_x = ca.cross(a, ca.DM([1.0, 0.0, 0.0]))
    axis_y = ca.cross(a, ca.DM([0.0, 1.0, 0.0]))
    axis = ca.if_else(ca.norm_2(axis_x) < 1e-6, axis_y, axis_x)
    q_anti = ca.vertcat(0.0, axis / ca.norm_2(axis))

    # half-way construction: [1 + a.b, a x b] is 2 cos(beta/2) [cos(beta/2), lambda sin(beta/2)]
    q = ca.vertcat(1.0 + d, ca.cross(a, b))
    n_safe = ca.if_else(antiparallel, 1.0, ca.norm_2(q))
    return ca.if_else(antiparallel, q_anti, q / n_safe)


def R_bn(q: CasadiLike) -> Casadi:
    """BODY to NED rotation matrix of a quaternion.

    ``R = I + 2 w S(eps) + 2 S(eps)^2`` of the normalised ``q``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements ``(w, x, y, z)``.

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
    Twin of `more_transformations.quaternion.R_bn`. Fossen (2011), eq. 2.56, p. 28.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; written out in eq. 2.58, p. 29.

    Examples
    --------
    >>> from more_transformations.casadi import quaternion
    >>> quaternion.R_bn([1.0, 0.0, 0.0, 0.0]).shape
    (3, 3)
    """
    q = normalize(q)
    S = skew(q[1:4])
    return ca.DM.eye(3) + 2 * q[0] * S + 2 * (S @ S)  # (Fossen 2011, eq. 2.56)


def R_nb(q: CasadiLike) -> Casadi:
    """NED to BODY rotation matrix of a quaternion, ``R_bn^T``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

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
    Twin of `more_transformations.quaternion.R_nb`.

    References
    ----------
    .. [1] Fossen (2011), Property 2.1, p. 20, and p. 29.
    """
    return R_bn(q).T


def from_R_bn(R: CasadiLike) -> Casadi:
    """Unit quaternion of a BODY to NED rotation matrix, with ``w >= 0``.

    Shepperd's method: the extraction selected by the largest of ``tr R``,
    ``R11``, ``R22``, ``R33``.

    Parameters
    ----------
    R : SX, MX, DM or nested sequence
        3x3 rotation matrix.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.from_R_bn`. Fossen (2011),
    Algorithm 2.2, p. 32.

    References
    ----------
    .. [1] Fossen (2011), Algorithm 2.2, p. 32.
    """
    R = _mat(R, 3, 3, "R")
    r00, r11, r22 = R[0, 0], R[1, 1], R[2, 2]
    tr = r00 + r11 + r22

    # index of the largest of R11, R22, R33, tr R
    c0 = tr > ca.fmax(ca.fmax(r00, r11), r22)
    c1 = ca.logic_and(r00 >= r11, r00 >= r22)
    c2 = r11 >= r22

    def _s(selected: CasadiLike, radicand: CasadiLike) -> Casadi:
        # 2 sqrt(radicand); a harmless value in the branches not taken
        return 2.0 * ca.sqrt(ca.if_else(selected, radicand, 0.25))

    s0 = _s(c0, 1.0 + tr)
    s1 = _s(ca.logic_and(ca.logic_not(c0), c1), 1.0 + r00 - r11 - r22)
    s2 = _s(ca.logic_and(ca.logic_not(c0), ca.logic_and(ca.logic_not(c1), c2)), 1.0 + r11 - r00 - r22)
    s3 = _s(
        ca.logic_and(ca.logic_not(c0), ca.logic_and(ca.logic_not(c1), ca.logic_not(c2))),
        1.0 + r22 - r00 - r11,
    )

    q0 = ca.vertcat(0.25 * s0, (R[2, 1] - R[1, 2]) / s0, (R[0, 2] - R[2, 0]) / s0, (R[1, 0] - R[0, 1]) / s0)
    q1 = ca.vertcat((R[2, 1] - R[1, 2]) / s1, 0.25 * s1, (R[0, 1] + R[1, 0]) / s1, (R[0, 2] + R[2, 0]) / s1)
    q2 = ca.vertcat((R[0, 2] - R[2, 0]) / s2, (R[0, 1] + R[1, 0]) / s2, 0.25 * s2, (R[1, 2] + R[2, 1]) / s2)
    q3 = ca.vertcat((R[1, 0] - R[0, 1]) / s3, (R[0, 2] + R[2, 0]) / s3, (R[1, 2] + R[2, 1]) / s3, 0.25 * s3)

    q = ca.if_else(c0, q0, ca.if_else(c1, q1, ca.if_else(c2, q2, q3)))
    q = q / ca.norm_2(q)  # guard against round-off in R
    return ca.if_else(q[0] < 0.0, -q, q)  # canonical w >= 0


def from_euler(phi: CasadiLike, theta: CasadiLike, psi: CasadiLike) -> Casadi:
    """Unit quaternion of ZYX Euler angles.

    Parameters
    ----------
    phi, theta, psi : SX, MX, DM or float
        Roll, pitch, yaw [rad].

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.from_euler`. Fossen (2011),
    Algorithm 2.2, p. 32.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22; Algorithm 2.2, p. 32.

    Examples
    --------
    >>> from more_transformations.casadi import quaternion
    >>> [float(x) for x in quaternion.from_euler(0.0, 0.0, 0.0).nz]
    [1.0, 0.0, 0.0, 0.0]
    """
    phi, theta, psi = _scalar(phi, "phi"), _scalar(theta, "theta"), _scalar(psi, "psi")
    cphi, sphi = ca.cos(phi / 2), ca.sin(phi / 2)
    cth, sth = ca.cos(theta / 2), ca.sin(theta / 2)
    cpsi, spsi = ca.cos(psi / 2), ca.sin(psi / 2)
    q = ca.vertcat(
        cphi * cth * cpsi + sphi * sth * spsi,
        sphi * cth * cpsi - cphi * sth * spsi,
        cphi * sth * cpsi + sphi * cth * spsi,
        cphi * cth * spsi - sphi * sth * cpsi,
    )
    return q / ca.norm_2(q)  # normalisation against round-off


def to_euler(q: CasadiLike) -> tuple[Casadi, Casadi, Casadi]:
    """ZYX Euler angles of a quaternion (normalised first).

    Near ``theta = +-90 deg`` ``phi = 0`` and ``psi = atan2(-R12, R22)``, as
    `more_transformations.casadi.euler.from_R_bn`.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    phi, theta, psi : SX, MX or DM
        Angles [rad].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.to_euler`. Fossen (2011), eqs.
    2.58, 2.78-2.80, pp. 29, 33.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.58, p. 29; Algorithm 2.3, eqs. 2.77-2.81, p. 33.
    """
    from more_transformations.casadi import euler

    q = _vec(q, 4, "q")
    q = q / ca.norm_2(q)
    eta, e1, e2, e3 = q[0], q[1], q[2], q[3]
    # the entries of R(q) the Euler extraction reads (Fossen 2011, eq. 2.58, p. 29)
    R = ca.vertcat(
        ca.horzcat(1 - 2 * (e2**2 + e3**2), 2 * (e1 * e2 - eta * e3), 0),
        ca.horzcat(2 * (e1 * e2 + eta * e3), 1 - 2 * (e1**2 + e3**2), 0),
        ca.horzcat(2 * (e1 * e3 - eta * e2), 2 * (e2 * e3 + eta * e1), 1 - 2 * (e1**2 + e2**2)),
    )
    phi, theta, psi = euler.from_R_bn(R)
    return phi, theta, psi


def body_to_ned(v: CasadiLike, q: CasadiLike) -> Casadi:
    """Rotate a BODY vector into NED with ``R(q)``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements.
    q : SX, MX, DM or sequence
        Four elements.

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
    Twin of `more_transformations.quaternion.body_to_ned`. Fossen (2011), eq.
    2.57, p. 28.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.57, p. 28.
    """
    return R_bn(q) @ _vec(v, 3, "v")


def ned_to_body(v: CasadiLike, q: CasadiLike) -> Casadi:
    """Rotate a NED vector into BODY with ``R(q)^T``.

    Parameters
    ----------
    v : SX, MX, DM or sequence
        Three elements.
    q : SX, MX, DM or sequence
        Four elements.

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
    Twin of `more_transformations.quaternion.ned_to_body`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.57, p. 28, with Property 2.1, p. 20.
    """
    return R_nb(q) @ _vec(v, 3, "v")


def T_quat(q: CasadiLike) -> Casadi:
    """4x3 matrix ``T(q) = 1/2 [-eps^T; w I + S(eps)]``, ``q_dot = T(q) omega``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements (not normalised here).

    Returns
    -------
    SX, MX or DM
        4x3 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.T_quat`. Fossen (2011), eq. 2.68, p. 30.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.63, p. 29, and eq. 2.68, p. 30.
    """
    q = _vec(q, 4, "q")
    eta, eps = q[0], q[1:4]
    return 0.5 * ca.vertcat(-eps.T, eta * ca.DM.eye(3) + skew(eps))


def q_dot(q: CasadiLike, omega: CasadiLike) -> Casadi:
    """Quaternion rate ``T(q) omega``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.
    omega : SX, MX, DM or sequence
        BODY angular velocity, three elements [rad/s].

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.q_dot`. Fossen (2011), eq. 2.62, p. 29.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.62, p. 29.
    """
    return T_quat(q) @ _vec(omega, 3, "omega")


def integrate(q: CasadiLike, omega: CasadiLike, dt: CasadiLike) -> Casadi:
    """Euler step ``q + dt T(q) omega``, normalised.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.
    omega : SX, MX, DM or sequence
        BODY angular velocity, three elements [rad/s].
    dt : SX, MX, DM or float
        Step [s].

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.integrate`. Fossen (2011),
    Algorithm 2.1, eq. 2.71, p. 31.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.71 and Algorithm 2.1, step 3, p. 31.
    """
    q = _vec(q, 4, "q")
    return normalize(q + _scalar(dt, "dt") * q_dot(q, omega))


def from_rotation_vector(phi: CasadiLike) -> Casadi:
    """Quaternion of a rotation vector, ``[cos(|phi|/2), sin(|phi|/2) phi/|phi|]``.

    Below ``|phi| = 1e-8`` the series of the sine is used, so that the value
    and its derivative stay finite at ``phi = 0``.

    Parameters
    ----------
    phi : SX, MX, DM or sequence
        Three elements [rad].

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.from_rotation_vector`. Sola
    (2017), eq. 101, p. 22.

    References
    ----------
    .. [1] Sola (2017), eq. 101, p. 22.
    """
    phi = _vec(phi, 3, "phi")
    n2 = ca.dot(phi, phi)
    small = n2 < 1e-16
    n = ca.sqrt(ca.if_else(small, 1.0, n2))
    half = 0.5 * n
    k = ca.if_else(small, 0.5 - n2 / 48.0, ca.sin(half) / n)
    c = ca.if_else(small, 1.0 - n2 / 8.0, ca.cos(half))
    return ca.vertcat(c, k * phi)


def to_rotation_vector(q: CasadiLike) -> Casadi:
    """Rotation vector of a quaternion, ``2 atan2(|eps|, w) eps/|eps|`` with ``w >= 0``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements (normalised here).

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
    Twin of `more_transformations.quaternion.to_rotation_vector`. Sola
    (2017), eqs. 105-106, p. 23.

    References
    ----------
    .. [1] Sola (2017), eqs. 105a-b and 106, p. 23.
    """
    q = normalize(q)
    q = ca.if_else(q[0] < 0.0, -q, q)
    e = q[1:4]
    n2 = ca.dot(e, e)
    small = n2 < 1e-16
    n = ca.sqrt(ca.if_else(small, 1.0, n2))
    k = ca.if_else(small, 2.0 / q[0] * (1.0 - n2 / (3.0 * q[0] ** 2)), 2.0 * ca.atan2(n, q[0]) / n)
    return k * e


def from_double_gibbs(a: CasadiLike) -> Casadi:
    """Quaternion of a double Gibbs vector, ``[2, a] / sqrt(4 + a^T a)``.

    Parameters
    ----------
    a : SX, MX, DM or sequence
        Three elements.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.from_double_gibbs`.

    References
    ----------
    .. [1] Sola, J. (2017), eq. 101, p. 22.
    """
    a = _vec(a, 3, "a")
    return ca.vertcat(2.0, a) / ca.sqrt(4.0 + ca.dot(a, a))


def _sinc(x: CasadiLike) -> Casadi:
    """``sin(x) / x``, finite at 0: a Taylor series for ``|x| < 0.1``, the quotient elsewhere.

    The series ``1 - x^2/6 + x^4/120 - x^6/5040 + x^8/362880`` leaves a truncation error below
    3e-18 at ``|x| = 0.1``, so both branches agree to 1e-15 at the switch.
    """
    small = ca.fabs(x) < 0.1
    x_safe = ca.if_else(small, 1.0, x)  # keeps the branch not taken finite
    x2 = x * x
    series = 1.0 - x2 / 6.0 * (1.0 - x2 / 20.0 * (1.0 - x2 / 42.0 * (1.0 - x2 / 72.0)))
    return ca.if_else(small, series, ca.sin(x_safe) / x_safe)


def slerp(q1: CasadiLike, q2: CasadiLike, t: CasadiLike) -> Casadi:
    """Spherical linear interpolation along the shorter arc, exact for every real ``t``.

    ``slerp(q1, q2, t) = q1 (q1* x q2)^t`` (Shoemake 1985, sec. 3.3, p. 248). The sign of ``q2``
    is flipped when ``q1 . q2 < 0``.

    Parameters
    ----------
    q1, q2 : SX, MX, DM or sequence
        Four elements each.
    t : SX, MX, DM or float
        Scalar; 0 gives ``q1``, 1 gives ``q2``, a value outside [0, 1]
        extrapolates along the same geodesic.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.slerp`, which gives the derivation
    ``r^t = (cos t phi, v t sinc(t phi) / sinc(phi))``. Difference: ``t`` is a
    scalar, and ``sinc`` switches to its Taylor series for ``|x| < 0.1`` (both
    branches agree to 1e-15 there) so the graph has no division by zero.

    References
    ----------
    .. [1] Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer
       Graphics*, 19(3), 245-254, sec. 3.3, p. 248.
    """
    t = _scalar(t, "t")
    q1 = normalize(q1)
    q2 = normalize(q2)
    r = multiply(conjugate(q1), q2)  # relative rotation r = q1* x q2
    r = ca.if_else(r[0] < 0.0, -r, r)  # q and -q are the same rotation: take the shorter arc
    v = r[1:4]
    n2 = ca.dot(v, v)
    n = ca.if_else(n2 > 0.0, ca.sqrt(ca.if_else(n2 > 0.0, n2, 1.0)), 0.0)  # |v|, with a finite derivative at 0
    phi = ca.atan2(n, r[0])  # half angle of r, in [0, pi/2]
    scale = t * _sinc(t * phi) / _sinc(phi)  # sin(t phi) / |v| since |v| = sin phi
    return multiply(q1, ca.vertcat(ca.cos(t * phi), scale * v))


def J_body_to_eta(q: CasadiLike) -> Casadi:
    """7x6 kinematic Jacobian ``J(q) = diag(R(q), T(q))`` of the normalised ``q``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    SX, MX or DM
        7x6 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.J_body_to_eta`. Fossen (2011),
    eq. 2.69, p. 30.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30.
    """
    q = normalize(q)
    return ca.diagcat(R_bn(q), T_quat(q))


def J_eta_to_body(q: CasadiLike) -> Casadi:
    """6x7 pseudo-inverse ``diag(R^T, 4 T^T)`` of `J_body_to_eta`.

    Exact for a unit quaternion, since ``T^T T = I/4``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    SX, MX or DM
        6x7 matrix.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.J_eta_to_body`. Fossen (2011), eq. 2.63, p. 29.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30 (inverse form).
    """
    q = normalize(q)
    return ca.diagcat(R_bn(q).T, 4.0 * T_quat(q).T)


def eta_dot(eta: CasadiLike, nu: CasadiLike) -> Casadi:
    """Rates of the quaternion pose from the BODY twist, ``J(q) nu``.

    Parameters
    ----------
    eta : SX, MX, DM or sequence
        Pose ``(x, y, z, w, x, y, z)``, or the quaternion ``(w, x, y, z)``
        alone.
    nu : SX, MX, DM or sequence
        BODY twist, six elements.

    Returns
    -------
    SX, MX or DM
        Column of seven elements.

    Raises
    ------
    ValueError
        If ``eta`` has neither 4 nor 7 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.eta_dot`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30.
    """
    return J_body_to_eta(_quaternion_of(eta)) @ _vec(nu, 6, "nu")


def nu_from_eta_dot(eta: CasadiLike, eta_dot: CasadiLike) -> Casadi:
    """BODY twist from the rates of the quaternion pose, ``J(q)^+ eta_dot``.

    Parameters
    ----------
    eta : SX, MX, DM or sequence
        Pose ``(x, y, z, w, x, y, z)``, or the quaternion alone.
    eta_dot : SX, MX, DM or sequence
        Seven elements.

    Returns
    -------
    SX, MX or DM
        Column of six elements.

    Raises
    ------
    ValueError
        If ``eta`` has neither 4 nor 7 elements.
        Also if an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.nu_from_eta_dot`.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.69, p. 30 (inverse form).
    """
    return J_eta_to_body(_quaternion_of(eta)) @ _vec(eta_dot, 7, "eta_dot")


def normalization_feedback(q: CasadiLike, omega: CasadiLike, *, gamma: float = 100.0) -> Casadi:
    """Quaternion rate with normalisation feedback, ``T(q) omega + (gamma/2)(1 - q^T q) q``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.
    omega : SX, MX, DM or sequence
        BODY angular velocity, three elements [rad/s].
    gamma : float, optional
        Feedback gain [1/s].

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.normalization_feedback`. Fossen
    (2011), eq. 2.73, p. 31.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.73-2.75, p. 31.
    """
    q = _vec(q, 4, "q")
    gamma = _finite_scalar(gamma, "gamma")
    return q_dot(q, omega) + (gamma / 2.0) * (1.0 - ca.dot(q, q)) * q


def to_xyzw(q: CasadiLike) -> Casadi:
    """Reorder ``(w, x, y, z)`` to the ROS order ``(x, y, z, w)``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.to_xyzw`.
    """
    q = _vec(q, 4, "q")
    return ca.vertcat(q[1], q[2], q[3], q[0])


def from_xyzw(q: CasadiLike) -> Casadi:
    """Reorder the ROS order ``(x, y, z, w)`` to ``(w, x, y, z)``.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Four elements.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.from_xyzw`.
    """
    q = _vec(q, 4, "q")
    return ca.vertcat(q[3], q[0], q[1], q[2])



def angle_between(q1: CasadiLike, q2: CasadiLike) -> Casadi:
    """Angle of the rotation that takes ``q1`` to ``q2``, in [0, pi] [rad].

    Parameters
    ----------
    q1, q2 : SX, MX, DM or sequence
        Quaternions ``(w, x, y, z)``, four elements each.

    Returns
    -------
    SX, MX or DM
        ``2 atan2(|v|, |w|)`` of ``q1* x q2 = (w, v)`` [rad].

    Raises
    ------
    ValueError
        If an argument does not have four elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.angle_between`; no batch form. The norm of ``v`` has a
    finite derivative at 0.

    References
    ----------
    .. [1] Sola (2017), eqs. 124-125, p. 27, and 104-105, p. 23.
    """
    r = multiply(conjugate(_vec(q1, 4, "q1")), _vec(q2, 4, "q2"))
    n2 = ca.dot(r[1:4], r[1:4])
    n = ca.if_else(n2 > 0.0, ca.sqrt(ca.if_else(n2 > 0.0, n2, 1.0)), 0.0)  # |v|, with a finite derivative at 0
    return 2.0 * ca.atan2(n, ca.fabs(r[0]))


def error(q: CasadiLike, q_ref: CasadiLike) -> Casadi:
    """Error quaternion ``q_ref* x q`` of an attitude relative to a reference.

    Parameters
    ----------
    q, q_ref : SX, MX, DM or sequence
        Quaternions ``(w, x, y, z)``, four elements each.

    Returns
    -------
    SX, MX or DM
        Column of four elements.

    Raises
    ------
    ValueError
        If an argument does not have four elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.error`; no batch form.

    References
    ----------
    .. [1] Sola (2017), eq. 124, p. 27.
    """
    return multiply(conjugate(_vec(q_ref, 4, "q_ref")), _vec(q, 4, "q"))


def to_double_gibbs(q: CasadiLike) -> Casadi:
    """Double Gibbs vector of a quaternion, ``2 v / w``, the inverse of `from_double_gibbs`.

    Parameters
    ----------
    q : SX, MX, DM or sequence
        Quaternion ``(w, x, y, z)``, four elements.

    Returns
    -------
    SX, MX or DM
        Column of three elements; infinite or ``nan`` for a half turn (``w = 0``).

    Raises
    ------
    ValueError
        If ``q`` does not have four elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.to_double_gibbs`; no batch form.

    References
    ----------
    .. [1] Sola (2017), eq. 101, p. 22.
    """
    q = _vec(q, 4, "q")
    return 2.0 * q[1:4] / q[0]


def omega_matrix(omega: CasadiLike) -> Casadi:
    """Matrix ``Omega(omega)`` with ``q_dot = 1/2 Omega(omega) q``.

    Parameters
    ----------
    omega : SX, MX, DM or sequence
        BODY angular velocity, three elements [rad/s].

    Returns
    -------
    SX, MX or DM
        4x4 matrix ``[[0, -omega^T], [omega, -S(omega)]]``.

    Raises
    ------
    ValueError
        If ``omega`` does not have three elements.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.quaternion.omega_matrix`; no batch form.

    References
    ----------
    .. [1] Sola (2017), eqs. 199-200, p. 46.
    """
    w = _vec(omega, 3, "omega")
    return ca.vertcat(ca.horzcat(0.0, -w.T), ca.horzcat(w, -skew(w)))


class Quaternion:
    """Namespace of the functions of `more_transformations.casadi.quaternion`."""

    normalize = staticmethod(normalize)
    conjugate = staticmethod(conjugate)
    multiply = staticmethod(multiply)
    between_vectors = staticmethod(between_vectors)
    R_bn = staticmethod(R_bn)
    R_nb = staticmethod(R_nb)
    from_R_bn = staticmethod(from_R_bn)
    from_euler = staticmethod(from_euler)
    to_euler = staticmethod(to_euler)
    body_to_ned = staticmethod(body_to_ned)
    ned_to_body = staticmethod(ned_to_body)
    T_quat = staticmethod(T_quat)
    q_dot = staticmethod(q_dot)
    integrate = staticmethod(integrate)
    from_rotation_vector = staticmethod(from_rotation_vector)
    to_rotation_vector = staticmethod(to_rotation_vector)
    from_double_gibbs = staticmethod(from_double_gibbs)
    slerp = staticmethod(slerp)
    J_body_to_eta = staticmethod(J_body_to_eta)
    J_eta_to_body = staticmethod(J_eta_to_body)
    eta_dot = staticmethod(eta_dot)
    nu_from_eta_dot = staticmethod(nu_from_eta_dot)
    normalization_feedback = staticmethod(normalization_feedback)
    to_xyzw = staticmethod(to_xyzw)
    from_xyzw = staticmethod(from_xyzw)
    angle_between = staticmethod(angle_between)
    error = staticmethod(error)
    to_double_gibbs = staticmethod(to_double_gibbs)
    omega_matrix = staticmethod(omega_matrix)
