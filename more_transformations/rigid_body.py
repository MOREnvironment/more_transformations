"""Point-to-point transfer of velocity, acceleration, twist and wrench on a rigid body.

Lever-arm transforms: the dual of the 6 x 6 matrix ``H(r)`` of
`more_transformations.rotations.H_matrix`. All quantities must be expressed in
one consistent frame (typically BODY); the formulas hold in any frame as long
as every argument uses it. ``r_op`` is always the vector from point o, where
the input quantity is given, to point p, where the output is wanted. A typical
use is the lever-arm compensation of a sensor mounted at an offset from the
body origin.

Equations:

* ``v_p = v_o + omega x r_op`` (Fossen 2011, eq. 3.14, p. 47, and eq. 3.22,
  p. 49);
* ``a_p = a_o + alpha x r_op + omega x (omega x r_op)`` (the terms of Fossen
  2011, eq. 3.33, p. 50);
* ``nu_p = H(r_op) nu_o`` (Fossen 2011, eqs. 3.23-3.24, p. 49);
* ``tau_p = H(-r_op)^T tau_o = [f, m - r_op x f]`` (moment transfer of Fossen
  2011, eq. 3.39, p. 51).

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eqs. 3.14, 3.22-3.24, 3.33, 3.39, pp. 47-51.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import rotations as _rotations
from more_transformations._shapes import mat_vec, vector_batch

__all__ = ["transfer_velocity", "transfer_acceleration", "transfer_twist", "transfer_wrench"]


def transfer_velocity(v_o: ArrayLike, omega: ArrayLike, r_op: ArrayLike) -> NDArray[np.float64]:
    """Linear velocity of point p from the velocity of point o.

    ``v_p = v_o + omega x r_op``.

    Parameters
    ----------
    v_o : array_like, shape (3,) or (N, 3)
        Linear velocity at point o.
    omega : array_like, shape (3,) or (N, 3)
        Angular velocity of the body.
    r_op : array_like, shape (3,) or (N, 3)
        Vector from o to p, fixed in the body.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        Linear velocity at point p.

    Raises
    ------
    ValueError
        If an input does not have three elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.14, p. 47.

    Examples
    --------
    >>> from more_transformations import rigid_body
    >>> rigid_body.transfer_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0])
    array([0., 6., 0.])
    """
    v_o = vector_batch(v_o, 3, "v_o")
    omega = vector_batch(omega, 3, "omega")
    r_op = vector_batch(r_op, 3, "r_op")
    return np.asarray(v_o + np.cross(omega, r_op))  # (Fossen 2011, eq. 3.14, p. 47)


def transfer_acceleration(
    a_o: ArrayLike, omega: ArrayLike, alpha: ArrayLike, r_op: ArrayLike
) -> NDArray[np.float64]:
    """Linear acceleration of point p from the acceleration of point o.

    ``a_p = a_o + alpha x r_op + omega x (omega x r_op)``: the tangential and
    the centripetal term.

    Parameters
    ----------
    a_o : array_like, shape (3,) or (N, 3)
        Linear acceleration at point o.
    omega : array_like, shape (3,) or (N, 3)
        Angular velocity of the body.
    alpha : array_like, shape (3,) or (N, 3)
        Angular acceleration of the body.
    r_op : array_like, shape (3,) or (N, 3)
        Vector from o to p, fixed in the body.

    Returns
    -------
    numpy.ndarray, shape (3,) or (N, 3)
        Linear acceleration at point p.

    Raises
    ------
    ValueError
        If an input does not have three elements.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.33, p. 50.

    Examples
    --------
    >>> from more_transformations import rigid_body
    >>> rigid_body.transfer_acceleration([0.0] * 3, [0.0, 0.0, 2.0], [0.0] * 3, [3.0, 0.0, 0.0])
    array([-12.,   0.,   0.])
    """
    a_o = vector_batch(a_o, 3, "a_o")
    omega = vector_batch(omega, 3, "omega")
    alpha = vector_batch(alpha, 3, "alpha")
    r_op = vector_batch(r_op, 3, "r_op")
    return np.asarray(a_o + np.cross(alpha, r_op) + np.cross(omega, np.cross(omega, r_op)))  # (Fossen 2011, eq. 3.33, p. 50)


def transfer_twist(nu: ArrayLike, r_op: ArrayLike) -> NDArray[np.float64]:
    """Twist ``[v, omega]`` transferred from point o to point p.

    ``nu_p = H(r_op) nu_o = [v_o + omega x r_op, omega]``. The angular part
    does not depend on the point.

    Parameters
    ----------
    nu : array_like, shape (6,) or (N, 6)
        Twist ``[u, v, w, p, q, r]`` at point o.
    r_op : array_like, shape (3,) or (N, 3)
        Vector from o to p, fixed in the body.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        Twist at point p.

    Raises
    ------
    ValueError
        If ``nu`` does not have six elements or ``r_op`` three.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.23, p. 49.

    Examples
    --------
    >>> from more_transformations import rigid_body
    >>> rigid_body.transfer_twist([0, 0, 0, 0, 0, 2.0], [3.0, 0.0, 0.0])
    array([0., 6., 0., 0., 0., 2.])
    """
    nu = vector_batch(nu, 6, "nu")
    return mat_vec(_rotations.H_matrix(r_op), nu)  # (Fossen 2011, eq. 3.23, p. 49)


def transfer_wrench(tau: ArrayLike, r_op: ArrayLike) -> NDArray[np.float64]:
    """Wrench ``[f, m]`` transferred from point o to point p.

    ``tau_p = H(-r_op)^T tau_o = [f, m - r_op x f]``. The force does not
    depend on the point; the moment picks up the lever-arm term. With the same
    ``r_op`` as `transfer_twist`, mechanical power is invariant:
    ``nu_p^T tau_p = nu_o^T tau_o``.

    Parameters
    ----------
    tau : array_like, shape (6,) or (N, 6)
        Wrench ``[fx, fy, fz, mx, my, mz]`` about point o.
    r_op : array_like, shape (3,) or (N, 3)
        Vector from o to p, fixed in the body.

    Returns
    -------
    numpy.ndarray, shape (6,) or (N, 6)
        Wrench about point p.

    Raises
    ------
    ValueError
        If ``tau`` does not have six elements or ``r_op`` three.

    References
    ----------
    .. [1] Fossen (2011), eq. 3.39, p. 51.

    Examples
    --------
    >>> from more_transformations import rigid_body
    >>> rigid_body.transfer_wrench([0.0, 10.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0])
    array([  0.,  10.,   0.,   0.,   0., -30.])
    """
    tau = vector_batch(tau, 6, "tau")
    r_op = vector_batch(r_op, 3, "r_op")
    return mat_vec(np.swapaxes(_rotations.H_matrix(-r_op), -1, -2), tau)  # (Fossen 2011, eq. 3.39, p. 51)


class RigidBody:
    """Namespace of the functions of `more_transformations.rigid_body`."""

    transfer_velocity = staticmethod(transfer_velocity)
    transfer_acceleration = staticmethod(transfer_acceleration)
    transfer_twist = staticmethod(transfer_twist)
    transfer_wrench = staticmethod(transfer_wrench)
