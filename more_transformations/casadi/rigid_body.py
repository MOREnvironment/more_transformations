"""CasADi form of `more_transformations.rigid_body`: lever-arm transfer between two points.

Same names and signatures as the NumPy module. All quantities are in one
frame and ``r_op`` points from point ``o`` to point ``p``. See the NumPy
module for the equations and the references.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 3.14, 3.22-3.24, 3.33, 3.39, pp. 47-51.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.rotations import H_matrix
from more_transformations.casadi.utils import _vec

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = ["transfer_velocity", "transfer_acceleration", "transfer_twist", "transfer_wrench"]


def transfer_velocity(v_o: CasadiLike, omega: CasadiLike, r_op: CasadiLike) -> Casadi:
    """Velocity at point ``p``, ``v_o + omega x r_op``.

    Parameters
    ----------
    v_o, omega, r_op : SX, MX, DM or sequence
        Three elements each: velocity at ``o`` [m/s], angular velocity
        [rad/s], lever arm [m].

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
    Twin of `more_transformations.rigid_body.transfer_velocity`. Fossen
    (2011), eq. 3.14, p. 47.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.14, p. 47.

    Examples
    --------
    >>> from more_transformations.casadi import rigid_body
    >>> [float(x) for x in rigid_body.transfer_velocity([0, 0, 0], [0, 0, 1], [1, 0, 0]).nz]
    [0.0, 1.0, 0.0]
    """
    return _vec(v_o, 3, "v_o") + ca.cross(_vec(omega, 3, "omega"), _vec(r_op, 3, "r_op"))


def transfer_acceleration(
    a_o: CasadiLike, omega: CasadiLike, alpha: CasadiLike, r_op: CasadiLike
) -> Casadi:
    """Acceleration at point ``p``, ``a_o + alpha x r_op + omega x (omega x r_op)``.

    Parameters
    ----------
    a_o, omega, alpha, r_op : SX, MX, DM or sequence
        Three elements each: acceleration at ``o`` [m/s^2], angular velocity
        [rad/s], angular acceleration [rad/s^2], lever arm [m].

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
    Twin of `more_transformations.rigid_body.transfer_acceleration`. Fossen
    (2011), eq. 3.33, p. 50.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.33, p. 50.
    """
    omega, r_op = _vec(omega, 3, "omega"), _vec(r_op, 3, "r_op")
    return _vec(a_o, 3, "a_o") + ca.cross(_vec(alpha, 3, "alpha"), r_op) + ca.cross(omega, ca.cross(omega, r_op))


def transfer_twist(nu: CasadiLike, r_op: CasadiLike) -> Casadi:
    """Twist at point ``p``, ``H(r_op) nu``.

    Parameters
    ----------
    nu : SX, MX, DM or sequence
        Twist at ``o``, six elements.
    r_op : SX, MX, DM or sequence
        Lever arm, three elements [m].

    Returns
    -------
    SX, MX or DM
        Column of six elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rigid_body.transfer_twist`. Fossen (2011), eq. 3.23, p. 49.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.23, p. 49.
    """
    return H_matrix(r_op) @ _vec(nu, 6, "nu")


def transfer_wrench(tau: CasadiLike, r_op: CasadiLike) -> Casadi:
    """Wrench at point ``p``, ``H(-r_op)^T tau``.

    Parameters
    ----------
    tau : SX, MX, DM or sequence
        Force and moment at ``o``, six elements.
    r_op : SX, MX, DM or sequence
        Lever arm, three elements [m].

    Returns
    -------
    SX, MX or DM
        Column of six elements.

    Raises
    ------
    ValueError
        If an argument does not have the shape given under Parameters.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.rigid_body.transfer_wrench`. Fossen (2011), eq. 3.39, p. 51.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.39, p. 51.
    """
    return H_matrix(-_vec(r_op, 3, "r_op")).T @ _vec(tau, 6, "tau")


class RigidBody:
    """Namespace of the functions of `more_transformations.casadi.rigid_body`."""

    transfer_velocity = staticmethod(transfer_velocity)
    transfer_acceleration = staticmethod(transfer_acceleration)
    transfer_twist = staticmethod(transfer_twist)
    transfer_wrench = staticmethod(transfer_wrench)
