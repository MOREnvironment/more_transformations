"""CasADi form of the graph-compatible functions of `more_transformations.linalg`.

``is_symmetric``, ``ensure_symmetric``, ``is_positive_definite`` and
``assert_positive_definite`` test values and raise or warn, which a graph
cannot do; use the NumPy versions on parameters before the graph is built.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Eq. 6.40, p. 118.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca

from more_transformations.casadi.utils import _square, as_matrix

if TYPE_CHECKING:
    from more_transformations.casadi.utils import Casadi, CasadiLike
__all__ = ["symmetrize", "safe_inverse", "transform_covariance"]


def symmetrize(M: CasadiLike) -> Casadi:
    """Symmetric part ``(M + M^T) / 2``.

    Parameters
    ----------
    M : SX, MX, DM or nested sequence
        Square matrix.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``M`` is not square.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.linalg.symmetrize`. Difference: no
    ``inplace`` argument. Fossen (2011), eq. 6.40, p. 118.

    References
    ----------
    .. [1] Fossen (2011), eq. 6.40, p. 118.

    Examples
    --------
    >>> from more_transformations.casadi import linalg
    >>> linalg.symmetrize([[1.0, 2.0], [0.0, 1.0]]).full().tolist()
    [[1.0, 1.0], [1.0, 1.0]]
    """
    M = _square(M, "M")
    return 0.5 * (M + M.T)


def safe_inverse(M: CasadiLike) -> Casadi:
    """Matrix inverse, ``ca.inv``.

    Parameters
    ----------
    M : SX, MX, DM or nested sequence
        Square matrix.

    Returns
    -------
    SX, MX or DM

    Raises
    ------
    ValueError
        If ``M`` is not square.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.linalg.safe_inverse`. Differences: no
    ``rcond`` argument, and no pseudo-inverse fallback for a singular matrix
    (a value-dependent branch).
    """
    return ca.inv(_square(M, "M"))



def transform_covariance(P: CasadiLike, T: CasadiLike) -> Casadi:
    """Covariance of a linearly transformed vector, ``T P T^T``, symmetrised.

    Parameters
    ----------
    P : SX, MX, DM or nested sequence
        Square covariance matrix, n x n.
    T : SX, MX, DM or nested sequence
        Matrix of the transformation, m x n.

    Returns
    -------
    SX, MX or DM
        ``(C + C^T) / 2`` with ``C = T P T^T``, m x m.

    Raises
    ------
    ValueError
        If ``P`` is not square or ``T`` does not have as many columns as ``P``.
    TypeError
        If an argument is not a number or a sequence of numbers.

    Notes
    -----
    Twin of `more_transformations.linalg.transform_covariance`; no batch form.

    References
    ----------
    .. [1] Sola, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in
       robotics. arXiv:1812.01537, section III-H, eqs. 54-55.

    Examples
    --------
    >>> from more_transformations.casadi import linalg
    >>> linalg.transform_covariance([[4.0, 0.0], [0.0, 1.0]], [[0.0, -1.0], [1.0, 0.0]]).full().tolist()
    [[1.0, 0.0], [0.0, 4.0]]
    """
    P = _square(P, "P")
    T = as_matrix(T)
    if T.shape[1] != P.shape[0]:
        raise ValueError(f"T must have {P.shape[0]} columns, got shape {T.shape}")
    C = T @ P @ T.T
    return 0.5 * (C + C.T)


class LinAlg:
    """Namespace of the functions of `more_transformations.casadi.linalg`."""

    symmetrize = staticmethod(symmetrize)
    safe_inverse = staticmethod(safe_inverse)
    transform_covariance = staticmethod(transform_covariance)
