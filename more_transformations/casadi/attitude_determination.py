"""CasADi form of the closed-form functions of `more_transformations.attitude_determination`.

Same names and signatures as the NumPy module, for one measurement at a time.
``quest`` and ``pose_from_markers`` have no graph form (they need an
eigenvalue or SVD solve); use the NumPy versions. See the NumPy module for the
equations and the references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 2.15-2.16, p. 22, and eq. 2.58, p. 29;
   section 11.5.2, eqs. 11.266-11.269, p. 337.
.. [2] Shuster, M. D. and Oh, S. D. (1981). Three-axis attitude determination
   from vector observations. *Journal of Guidance and Control*, 4(1):70-77.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi import euler
from more_transformations.casadi.utils import _finite_scalar, _scalar, _vec, _wrap_pm_pi

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = ["roll_pitch_from_acc", "roll_pitch_yaw_static", "tilt_compensated_heading", "pitch_heading_from_baseline"]


def roll_pitch_from_acc(f: CasadiLike, *, b_acc: CasadiLike | None = None) -> tuple[Casadi, Casadi]:
    """Roll and pitch at rest from the specific force.

    ``phi = atan2(-f_y, -f_z)``, ``theta = atan2(f_x, sqrt(f_y^2 + f_z^2))``
    with ``f`` the bias-compensated specific force.

    Parameters
    ----------
    f : SX, MX, DM or sequence
        Specific force, three elements [m/s^2].
    b_acc : SX, MX, DM or sequence, optional
        Accelerometer bias, subtracted from ``f``.

    Returns
    -------
    phi, theta : SX, MX or DM
        Roll and pitch [rad].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.attitude_determination.roll_pitch_from_acc`;
    one measurement, no (N, 3) batch. Fossen (2011), eqs. 11.268-11.269, p. 337.

    References
    ----------
    .. [1] Fossen (2011), eqs. 11.266-11.269, p. 337 (with ``a = -f``).

    Examples
    --------
    >>> from more_transformations.casadi import attitude_determination as ad
    >>> phi, theta = ad.roll_pitch_from_acc([0.0, 0.0, -9.81])
    >>> abs(float(phi)) + abs(float(theta))
    0.0
    """
    f = _vec(f, 3, "f")
    if b_acc is not None:
        f = f - _vec(b_acc, 3, "b_acc")
    phi = _wrap_pm_pi(ca.atan2(-f[1], -f[2]))  # (-pi, pi], as the NumPy form
    theta = ca.atan2(f[0], ca.sqrt(f[1] ** 2 + f[2] ** 2))
    return phi, theta


def roll_pitch_yaw_static(
    f: CasadiLike, m: CasadiLike | None = None, *, declination: CasadiLike = 0.0
) -> Casadi:
    """Static roll, pitch and, with a magnetometer, yaw.

    The yaw is ``wrap(atan2(-m_y, m_x) + declination)`` of the
    tilt-compensated magnetometer reading.

    Parameters
    ----------
    f : SX, MX, DM or sequence
        Specific force, three elements.
    m : SX, MX, DM or sequence, optional
        Magnetometer reading, three elements.
    declination : SX, MX, DM or float, optional
        Magnetic declination [rad], added to the yaw.

    Returns
    -------
    tuple
        ``(phi, theta)``, or ``(phi, theta, psi)`` if ``m`` is given [rad].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.attitude_determination.roll_pitch_yaw_static`;
    one measurement, no batch.

    References
    ----------
    .. [1] Fossen (2011), eqs. 11.266-11.269, p. 337 (with ``a = -f``), and eqs. 2.15-2.16, p. 22.
    """
    declination = _finite_scalar(declination, "declination")
    phi, theta = roll_pitch_from_acc(f)
    if m is None:
        return phi, theta
    m = _vec(m, 3, "m")
    declination = _finite_scalar(declination, "declination")
    # rows 1-2 of R_bn(phi, theta, 0) m
    R = euler.R_bn(phi, theta, 0.0)
    mx = R[0, 0] * m[0] + R[0, 1] * m[1] + R[0, 2] * m[2]
    my = R[1, 0] * m[0] + R[1, 1] * m[1] + R[1, 2] * m[2]
    psi = _wrap_pm_pi(ca.atan2(-my, mx) + declination)
    return phi, theta, psi



def tilt_compensated_heading(
    m: CasadiLike, phi: CasadiLike, theta: CasadiLike, *, declination: CasadiLike = 0.0
) -> Casadi:
    """True heading from a magnetometer reading and the roll and pitch.

    Parameters
    ----------
    m : SX, MX, DM or sequence
        Magnetometer reading in BODY, three elements.
    phi, theta : SX, MX, DM or float
        Roll and pitch [rad].
    declination : SX, MX, DM or float, optional
        Magnetic declination, east positive [rad].

    Returns
    -------
    SX, MX or DM
        The heading [rad] in (-pi, pi].

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.attitude_determination.tilt_compensated_heading`; no batch form.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.15-2.16, p. 22.
    """
    m = _vec(m, 3, "m")
    phi, theta, declination = _scalar(phi, "phi"), _scalar(theta, "theta"), _finite_scalar(declination, "declination")
    sp, cp, st, ct = ca.sin(phi), ca.cos(phi), ca.sin(theta), ca.cos(theta)
    hx = m[0] * ct + m[1] * sp * st + m[2] * cp * st
    hy = m[1] * cp - m[2] * sp
    return _wrap_pm_pi(ca.atan2(-hy, hx) + declination)


def pitch_heading_from_baseline(
    b_ned: CasadiLike, b_body: CasadiLike, *, length: CasadiLike | None = None
) -> tuple[Casadi, Casadi]:
    """Pitch and heading from a two-antenna baseline, with the roll taken as 0.

    Parameters
    ----------
    b_ned : SX, MX, DM or sequence
        The baseline in NED, three elements [m].
    b_body : SX, MX, DM or sequence
        The same baseline in BODY, three elements [m]; not along the body y axis.
    length : SX, MX, DM or float, optional
        The true baseline length [m], keyword only: the down component of ``b_ned`` is taken at this
        length, ``b_d length / |b_ned|``; ``None`` uses ``b_ned`` as measured.

    Returns
    -------
    theta, psi : SX, MX or DM
        Pitch and heading [rad], ``psi`` in (-pi, pi]; of the two pitch angles that fit the vertical
        component the one with the smaller ``|theta|``.

    Raises
    ------
    ValueError
        If an argument does not have three elements, or a numeric ``b_body`` lies along the body y axis,
        or a numeric ``length`` is not finite and positive, or a numeric ``b_ned`` is zero with ``length``
        (not checked in a graph).
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.attitude_determination.pitch_heading_from_baseline`; no batch form.
    With ``length`` the result does not depend on the measured length of ``b_ned``, only on its
    direction.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.18, p. 22.
    .. [2] Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation
       Systems*, 2nd ed. Artech House: attitude from two GNSS antennas (no equation number).
    .. [3] Teunissen, P. J. G. (2010). Integer least-squares theory for the GNSS compass. *Journal of
       Geodesy*, 84(7), 433-447: heading and elevation of the baseline, eq. (2), p. 435; the a priori
       known baseline length of the GNSS compass, sec. 1, p. 434.
    """
    bn, bb = _vec(b_ned, 3, "b_ned"), _vec(b_body, 3, "b_body")
    b_d = bn[2]
    if length is not None:
        L = _finite_scalar(length, "length")
        if not isinstance(L, (ca.SX, ca.MX)) and not float(L) > 0.0:
            raise ValueError(f"length must be positive, got {float(L)}")
        n = ca.norm_2(bn)
        if isinstance(n, ca.DM) and float(n) == 0.0:
            raise ValueError("b_ned is zero: its direction, and so the scaled down component, is undefined")
        b_d = b_d * L / n  # the down component at the true length
    r = ca.hypot(bb[0], bb[2])
    if isinstance(r, ca.DM) and float(r) == 0.0:
        raise ValueError("b_body lies along the body y axis: the pitch is not determined")
    a = ca.atan2(bb[2], bb[0])
    r_safe = ca.if_else(r > 0.0, r, 1.0)
    s = ca.asin(ca.fmin(1.0, ca.fmax(-1.0, b_d / r_safe)))
    th1, th2 = _wrap_pm_pi(a - s), _wrap_pm_pi(a - math.pi + s)
    theta = ca.if_else(ca.fabs(th1) <= ca.fabs(th2), th1, th2)
    psi = _wrap_pm_pi(ca.atan2(bn[1], bn[0]) - ca.atan2(bb[1], bb[0] * ca.cos(theta) + bb[2] * ca.sin(theta)))
    return theta, psi


class AttitudeDetermination:
    """Namespace of the functions of `more_transformations.casadi.attitude_determination`."""

    roll_pitch_from_acc = staticmethod(roll_pitch_from_acc)
    roll_pitch_yaw_static = staticmethod(roll_pitch_yaw_static)
    tilt_compensated_heading = staticmethod(tilt_compensated_heading)
    pitch_heading_from_baseline = staticmethod(pitch_heading_from_baseline)
