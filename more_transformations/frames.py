"""NED/FRD and ENU/FLU conventions (ROS REP-103).

Marine convention: world frame North-East-Down (NED), body frame
Forward-Right-Down (FRD). ROS convention: world frame East-North-Up (ENU),
body frame Forward-Left-Up (FLU). All four frames are right-handed, so each
axis swap is a proper rotation (a 180 degree rotation) and its own inverse.

Equations:

* NED: x north, y east, z down; BODY: x forward, y starboard, z down
  (Fossen 2011, section 2.1, p. 17). ENU: x east, y north, z up; FLU: x
  forward, y left, z up (REP-103, "Axis Orientation").
* ``R_NED_ENU`` swaps x and y and negates z; ``R_FRD_FLU`` negates y and z.
* Attitude: ``R_enu_flu = R_NED_ENU R_bn R_FRD_FLU`` (Fossen 2011, eq. 2.8,
  p. 20, applied to each swap); quaternions through ``R(q)`` (Fossen 2011,
  eq. 2.56, p. 28) and Shepperd's extraction (Fossen 2011, Algorithm 2.2,
  p. 32).
* An (N, 3) array is N row vectors, ``v @ R.T``.
* Any other right-handed triad is a signed permutation of NED (world) or FRD
  (body); `R_world` and `R_body` give its rows, ``v_frame = R v_ned``, and
  `to_frame` applies ``Rw``, ``Rb`` to vectors, ``Rw R_bn Rb^T`` to rotations;
  `covariance_to_frame` gives ``T P T^T`` for a covariance.

References
----------
.. [1] Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion
   Control*. Wiley, Chichester. Section 2.1, p. 17; eq. 2.8, p. 20; eq. 2.56,
   p. 28; Algorithm 2.2, p. 32.
.. [2] Foote, T., Purvis, M. (2010). ROS Enhancement Proposal 103, "Standard
   Units of Measure and Coordinate Conventions".
   https://www.ros.org/reps/rep-0103.html
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from more_transformations import angles as _angles
from more_transformations import euler as _euler
from more_transformations import quaternion as _quaternion
from more_transformations._shapes import as_float as _as_float
from more_transformations._shapes import matrix_batch
from more_transformations._triads import _BODY_AXES, _WORLD_AXES, _key, _triad_rows

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "frame_name",
    "ned_to_enu",
    "enu_to_ned",
    "frd_to_flu",
    "flu_to_frd",
    "R_to_enu_flu",
    "R_from_enu_flu",
    "q_to_enu_flu",
    "q_from_enu_flu",
    "R_world",
    "R_body",
    "to_frame",
    "from_frame",
    "covariance_to_frame",
    "covariance_from_frame",
    "yaw_to_enu",
    "yaw_from_enu",
    "euler_to_enu_flu",
    "euler_from_enu_flu",
]

#: World-frame axis swap NED <-> ENU (its own inverse): ``v_enu = R_NED_ENU v_ned``.
R_NED_ENU = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
])
R_NED_ENU.setflags(write=False)

#: Body-frame axis swap FRD <-> FLU (its own inverse): ``v_flu = R_FRD_FLU v_frd``.
R_FRD_FLU = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
])
R_FRD_FLU.setflags(write=False)

_KINDS = ("world", "body", "rotation", "quat", "euler")


def frame_name(frame: str) -> str:
    """Normalised world-frame name.

    Parameters
    ----------
    frame : str
        ``"NED"`` or ``"ENU"``, in any case.

    Returns
    -------
    str
        ``"NED"`` or ``"ENU"``.

    Raises
    ------
    ValueError
        If ``frame`` is anything else.

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.frame_name(" enu ")
    'ENU'
    """
    name = frame.strip().upper() if isinstance(frame, str) else None
    if name not in ("NED", "ENU"):
        raise ValueError(f"frame must be 'NED' or 'ENU' (any case), got {frame!r}")
    return name


def _swap(R: NDArray[np.float64], v: ArrayLike) -> NDArray[np.float64]:
    """``R v`` for one vector (3,), or ``R v_i`` for each row of an (N, 3) array."""
    v = _as_float(v)
    if v.ndim >= 2 and v.shape[-1] == 3:
        return v @ R.T
    return R @ v.reshape(3)


def ned_to_enu(v: ArrayLike) -> NDArray[np.float64]:
    """World vector ``[n, e, d]`` to ``[e, n, u]``.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector, or one vector per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``v``. The swap is its own inverse, so this also
        converts ENU to NED.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or an (N, 3) array.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.ned_to_enu([1.0, 2.0, 3.0])
    array([ 2.,  1., -3.])
    """
    return _swap(R_NED_ENU, v)


def enu_to_ned(v: ArrayLike) -> NDArray[np.float64]:
    """World vector ``[e, n, u]`` to ``[n, e, d]``.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector, or one vector per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``v``.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or an (N, 3) array.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.enu_to_ned([2.0, 1.0, -3.0])
    array([1., 2., 3.])
    """
    return ned_to_enu(v)


def frd_to_flu(v: ArrayLike) -> NDArray[np.float64]:
    """Body vector ``[forward, right, down]`` to ``[forward, left, up]``.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector, or one vector per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``v``.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or an (N, 3) array.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.frd_to_flu([1.0, 2.0, 3.0])
    array([ 1., -2., -3.])
    """
    return _swap(R_FRD_FLU, v)


def flu_to_frd(v: ArrayLike) -> NDArray[np.float64]:
    """Body vector ``[forward, left, up]`` to ``[forward, right, down]``.

    Parameters
    ----------
    v : array_like, shape (3,) or (N, 3)
        Vector, or one vector per row.

    Returns
    -------
    numpy.ndarray
        Same shape as ``v``.

    Raises
    ------
    ValueError
        If ``v`` is not a 3-vector or an (N, 3) array.

    References
    ----------
    .. [1] Fossen (2011), p. 17; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.flu_to_frd([1.0, -2.0, -3.0])
    array([1., 2., 3.])
    """
    return frd_to_flu(v)


def R_to_enu_flu(R_bn: ArrayLike) -> NDArray[np.float64]:
    """BODY(FRD)-to-NED rotation matrix to the BODY(FLU)-to-ENU one.

    ``R_enu_flu = R_NED_ENU R_bn R_FRD_FLU``. A vehicle level and heading
    north (``R_bn = I``) becomes a +90 degree yaw about the ENU z axis;
    heading east becomes the identity.

    Parameters
    ----------
    R_bn : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY(FRD) to NED.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY(FLU) to ENU.

    Raises
    ------
    ValueError
        If ``R_bn`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.8, p. 20; Property 2.1, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import frames
    >>> frames.R_to_enu_flu(np.eye(3)) + 0.0
    array([[ 0., -1.,  0.],
           [ 1.,  0.,  0.],
           [ 0.,  0.,  1.]])
    """
    R_bn = matrix_batch(R_bn, 3, 3, "Input")
    return np.asarray(R_NED_ENU @ R_bn @ R_FRD_FLU)  # (Fossen 2011, eq. 2.8, p. 20, chained)


def R_from_enu_flu(R: ArrayLike) -> NDArray[np.float64]:
    """BODY(FLU)-to-ENU rotation matrix to the BODY(FRD)-to-NED one.

    Exact inverse of `R_to_enu_flu`; both swaps are involutory, so the
    formula is the same sandwich.

    Parameters
    ----------
    R : array_like, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY(FLU) to ENU.

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Rotation matrix BODY(FRD) to NED.

    Raises
    ------
    ValueError
        If ``R`` is not 3 x 3.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.8, p. 20; Property 2.1, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import frames
    >>> R = np.diag([1.0, -1.0, 1.0])
    >>> bool(np.allclose(frames.R_from_enu_flu(frames.R_to_enu_flu(R)), R))
    True
    """
    R = matrix_batch(R, 3, 3, "Input")
    return np.asarray(R_NED_ENU @ R @ R_FRD_FLU)  # (Fossen 2011, eq. 2.8, p. 20, chained)


def q_to_enu_flu(q: ArrayLike) -> NDArray[np.float64]:
    """BODY(FRD)-to-NED unit quaternion to the BODY(FLU)-to-ENU one.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Scalar-first quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Scalar-first quaternion in canonical form (``w >= 0``).

    Raises
    ------
    ValueError
        If ``q`` has a zero norm or is not a 4-vector.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; Algorithm 2.2, p. 32.

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.q_to_enu_flu([1.0, 0.0, 0.0, 0.0]).round(3) + 0.0
    array([0.707, 0.   , 0.   , 0.707])
    """
    return _quaternion.from_R_bn(R_to_enu_flu(_quaternion.R_bn(q)))


def q_from_enu_flu(q: ArrayLike) -> NDArray[np.float64]:
    """BODY(FLU)-to-ENU unit quaternion to the BODY(FRD)-to-NED one.

    Parameters
    ----------
    q : array_like, shape (4,) or (N, 4)
        Scalar-first quaternion ``(w, x, y, z)``.

    Returns
    -------
    numpy.ndarray, shape (4,) or (N, 4)
        Scalar-first quaternion in canonical form (``w >= 0``).

    Raises
    ------
    ValueError
        If ``q`` has a zero norm or is not a 4-vector.

    References
    ----------
    .. [1] Fossen (2011), eq. 2.56, p. 28; Algorithm 2.2, p. 32.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import frames
    >>> q = np.array([0.5, 0.5, 0.5, 0.5])
    >>> bool(np.allclose(frames.q_from_enu_flu(frames.q_to_enu_flu(q)), q))
    True
    """
    return _quaternion.from_R_bn(R_from_enu_flu(_quaternion.R_bn(q)))


@lru_cache(maxsize=None)
def _matrix(text: str, world: bool) -> NDArray[np.float64]:
    rows = _triad_rows(text, _WORLD_AXES if world else _BODY_AXES, "world frame" if world else "body frame")
    M = np.array(rows, dtype=float)
    M.setflags(write=False)
    return M


def R_world(frame: str) -> NDArray[np.float64]:
    """Axis matrix of a world frame: ``v_frame = R_world(frame) @ v_ned``.

    Parameters
    ----------
    frame : str
        Three letters from ``N``, ``E``, ``S``, ``W``, ``U``, ``D`` in any
        case, the directions of the frame's x, y and z axes: ``"NED"``,
        ``"ENU"``, ``"NWU"``, ...

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Read-only. Row ``k`` is the unit vector of axis ``k`` of the frame in
        NED coordinates, with N = (1, 0, 0), E = (0, 1, 0), D = (0, 0, 1) and
        S, W, U their negatives. The matrix is orthogonal with determinant +1.

    Raises
    ------
    TypeError
        If ``frame`` is not a string.
    ValueError
        If ``frame`` is not three such letters, uses one axis line (N/S, E/W,
        U/D) twice, or is left-handed.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), section 2.1, p. 17.

    Examples
    --------
    >>> from more_transformations import frames
    >>> bool((frames.R_world("enu") == frames.R_NED_ENU).all())
    True
    >>> frames.R_world("NWU") + 0.0
    array([[ 1.,  0.,  0.],
           [ 0., -1.,  0.],
           [ 0.,  0., -1.]])
    """
    return _matrix(_key(frame), True)


def R_body(body: str) -> NDArray[np.float64]:
    """Axis matrix of a body frame: ``v_body = R_body(body) @ v_frd``.

    Parameters
    ----------
    body : str
        Three letters from ``F``, ``B``, ``R``, ``L``, ``D``, ``U`` in any
        case (forward, backward, right, left, down, up), the directions of
        the body's x, y and z axes: ``"FRD"``, ``"FLU"``, ``"RDF"`` (the
        optical camera frame), ...

    Returns
    -------
    numpy.ndarray, shape (3, 3) or (N, 3, 3)
        Read-only. Row ``k`` is the unit vector of axis ``k`` in FRD
        coordinates, with F = (1, 0, 0), R = (0, 1, 0), D = (0, 0, 1) and B, L,
        U their negatives.

    Raises
    ------
    TypeError
        If ``body`` is not a string.
    ValueError
        If ``body`` is not three such letters, uses one axis line (F/B, R/L,
        U/D) twice, or is left-handed.

    References
    ----------
    .. [1] REP-103, "Axis Orientation" (body frame and optical frame);
       Fossen (2011), section 2.1, p. 17.

    Examples
    --------
    >>> from more_transformations import frames
    >>> bool((frames.R_body("FLU") == frames.R_FRD_FLU).all())
    True
    >>> frames.R_body("RDF") + 0.0
    array([[0., 1., 0.],
           [0., 0., 1.],
           [1., 0., 0.]])
    """
    return _matrix(_key(body), False)


def _blockdiag(R: NDArray[np.float64], n: int) -> NDArray[np.float64]:
    return R if n == 3 else np.block([[R, np.zeros((3, 3))], [np.zeros((3, 3)), R]])


def _per_item(
    f: Callable[[NDArray[np.float64]], ArrayLike],
    x: NDArray[np.float64],
    n_last: int,
    out_shape: tuple[int, ...],
) -> NDArray[np.float64]:
    """``f`` applied to each trailing item (last ``n_last`` dimensions) of ``x``; batch shape kept."""
    batch = x.shape[: x.ndim - n_last]
    out = [f(x[idx]) for idx in np.ndindex(batch)]
    return np.array(out, dtype=float).reshape(batch + out_shape)


def _check_kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS} (lower case), got {kind!r}")


def _matrices(frame: str, body: str, to: bool) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    Rw, Rb = R_world(frame), R_body(body)
    return (Rw, Rb) if to else (Rw.T, Rb.T)  # orthogonal: the inverse is the transpose


def _convert(x: ArrayLike, kind: str, frame: str, body: str, to: bool) -> NDArray[np.float64]:
    _check_kind(kind)
    Rw, Rb = _matrices(frame, body, to)
    x = _as_float(x)
    if kind in ("world", "body"):
        R = Rw if kind == "world" else Rb
        if x.ndim == 0 or x.shape[-1] not in (3, 6):
            raise ValueError(f"the last dimension must be 3 or 6, got shape {x.shape}")
        return x @ _blockdiag(R, x.shape[-1]).T
    # Rotation R_bn (body to world) of the new pair: Rw R Rb^T (Fossen 2011, eq. 2.8, p. 20).
    # Going back, the matrices are the transposes, so the same product undoes it.
    if kind == "rotation":
        if x.ndim < 2 or x.shape[-2:] != (3, 3):
            raise ValueError(f"a rotation must have shape (..., 3, 3), got {x.shape}")
        return Rw @ x @ Rb.T
    if kind == "quat":
        if x.ndim == 0 or x.shape[-1] != 4:
            raise ValueError(f"a quaternion must have shape (..., 4), got {x.shape}")
        return _per_item(lambda q: _quaternion.from_R_bn(Rw @ _quaternion.R_bn(q) @ Rb.T), x, 1, (4,))
    if x.ndim == 0 or x.shape[-1] != 3:
        raise ValueError(f"Euler angles must have shape (..., 3), got {x.shape}")
    return _per_item(
        lambda e: np.array(_euler.from_R_bn(Rw @ _euler.R_bn(e[0], e[1], e[2]) @ Rb.T)), x, 1, (3,))


def _convert_covariance(
    P: ArrayLike, kind: str, frame: str, body: str, to: bool
) -> NDArray[np.float64]:
    if kind not in ("world", "body"):
        raise ValueError(
            f"kind must be 'world' or 'body', got {kind!r}; the covariance of a rotation, quaternion "
            "or Euler angles needs the Jacobian of the conversion at the state")
    Rw, Rb = _matrices(frame, body, to)
    P = _as_float(P)
    if P.ndim < 2 or P.shape[-1] not in (3, 6) or P.shape[-2] != P.shape[-1]:
        raise ValueError(f"a covariance must have shape (..., n, n) with n = 3 or 6, got {P.shape}")
    T = _blockdiag(Rw if kind == "world" else Rb, P.shape[-1])
    return T @ P @ T.T


def to_frame(
    x: ArrayLike,
    *,
    kind: str,
    frame: str = "NED",
    body: str = "FRD",
) -> NDArray[np.float64]:
    """Convert a quantity from NED/FRD to the world frame ``frame`` and the body frame ``body``.

    Parameters
    ----------
    x : array_like
        The quantity in NED/FRD; its shape depends on ``kind``.
    kind : {"world", "body", "rotation", "quat", "euler"}
        Lower case only (``"World"`` is refused). ``"world"``: vector ``Rw v``; ``"body"``: vector ``Rb v``. The last
        dimension is 3 (a vector) or 6 (stacked [linear; angular], as in a
        twist, a wrench or a pose increment, converted with
        ``blockdiag(R, R)``); (N, 3) and (N, 6) are N rows.
        ``"rotation"``: ``R_bn`` (body to world) becomes ``Rw R_bn Rb^T``;
        shape (3, 3) or (N, 3, 3). ``"quat"``: scalar-first unit quaternion
        (4,) or (N, 4), converted through the rotation matrix, so that
        ``frame="ENU", body="FLU"`` equals `q_to_enu_flu`. ``"euler"``:
        ``[phi, theta, psi]`` (ZYX, ``R_bn``), shape (3,) or (N, 3),
        converted through the rotation matrix and ``euler.from_R_bn``.
    frame : str, optional
        World triad, see `R_world`. Default ``"NED"``.
    body : str, optional
        Body triad, see `R_body`. Default ``"FRD"``. Nothing is inferred from
        ``frame``: ``frame="ENU"`` alone leaves the body in FRD.

    Returns
    -------
    numpy.ndarray
        The quantity in (``frame``, ``body``), float, same shape as ``x``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, a triad is invalid (repeated axis line,
        left-handed, unknown letter) or the shape does not fit ``kind``.
    TypeError
        If a triad is not a string.

    Notes
    -----
    ``Rw`` and ``Rb`` are signed permutations, so vectors, matrices and
    covariances are converted without rounding. The Euler angles of the new
    pair are those of ``Rw R_bn Rb^T``, with ``theta`` in [-pi/2, pi/2]; where
    the new pair has ``cos(theta) <= 1.5e-8`` (gimbal lock) ``euler.from_R_bn``
    returns ``phi = 0`` and puts the whole rotation about the vertical in
    ``psi``, so the angles are then a different but equivalent set, and the
    attitude is only preserved to about ``2 cos(theta)``. Some triads put a
    level vehicle at the lock: a body whose x axis is down, such as
    ``"DFR"``, has ``R'[2, 0] = 1`` at ``R_bn = I``. For ENU/FLU use
    `euler_to_enu_flu`, which has no lock.

    The result is the same quantity in other axes, not a no-op at the
    default triads: a quaternion is returned canonical (``w >= 0``), and
    Euler angles are re-extracted, so they are re-wrapped (roll and yaw in
    (-pi, pi]) and rounded even for ``frame="NED", body="FRD"``. An empty
    batch gives an empty result.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20 (the
       rotation of a matrix between rotated frames), eq. 2.56, p. 28,
       Algorithm 2.2, p. 32 (quaternion), Algorithm 2.3, p. 33 (Euler).

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.to_frame([1.0, 2.0, 3.0], kind="world", frame="ENU")
    array([ 2.,  1., -3.])
    >>> frames.to_frame([1.0, 2.0, 3.0], kind="body", body="FLU")
    array([ 1., -2., -3.])
    """
    return _convert(x, kind, frame, body, to=True)


def from_frame(
    x: ArrayLike,
    *,
    kind: str,
    frame: str = "NED",
    body: str = "FRD",
) -> NDArray[np.float64]:
    """Convert a quantity from (``frame``, ``body``) back to NED/FRD, the inverse of `to_frame`.

    Parameters
    ----------
    x : array_like
        The quantity in (``frame``, ``body``).
    kind, frame, body
        As in `to_frame`.

    Returns
    -------
    numpy.ndarray
        The quantity in NED/FRD.

    Raises
    ------
    ValueError, TypeError
        As in `to_frame`.

    Notes
    -----
    To convert between two non-marine frames, apply `from_frame` with the
    first pair and then `to_frame` with the second. A quaternion comes back
    canonical (``w >= 0``): ``q`` and ``-q`` are one rotation, so
    ``from_frame(to_frame(q))`` is ``q`` or ``-q``. Euler angles come back as
    an equivalent set: re-wrapped, and, near gimbal lock of the pair, with
    the rotation about the vertical moved into ``psi`` (the angles can change
    by a few tenths of a radian, the attitude by about ``2 cos(theta)``).

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.

    Examples
    --------
    >>> from more_transformations import frames
    >>> frames.from_frame([2.0, 1.0, -3.0], kind="world", frame="ENU")
    array([1., 2., 3.])
    """
    return _convert(x, kind, frame, body, to=False)


def covariance_to_frame(
    P: ArrayLike, *, kind: str, frame: str = "NED", body: str = "FRD"
) -> NDArray[np.float64]:
    """Convert a covariance from NED/FRD to the world frame ``frame`` or the body frame ``body``.

    Parameters
    ----------
    P : array_like
        Covariance of shape (3, 3), (6, 6) or a batch (..., n, n) of them, of
        a vector (3) or of a stacked [linear; angular] vector (6).
    kind : {"world", "body"}
        Whether the vector is a world vector (``Rw``) or a body vector
        (``Rb``). Lower case only.
    frame : str, optional
        World triad, see `R_world`. Default ``"NED"``.
    body : str, optional
        Body triad, see `R_body`. Default ``"FRD"``.

    Returns
    -------
    numpy.ndarray
        ``T P T^T`` with ``T = R`` or ``blockdiag(R, R)``, same shape as ``P``.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"world"`` or ``"body"``, a triad is invalid, or
        ``P`` is not square with 3 or 6 rows. The covariance of a rotation,
        quaternion or Euler angles depends on the state through the Jacobian
        of the conversion, so a plain ``T P T^T`` would be wrong for it.
    TypeError
        If a triad is not a string.

    Notes
    -----
    ``T`` is a signed permutation, so the result is exact. A (3, 3) array
    passed to `to_frame` is read as three row vectors, not as a covariance;
    this function is the one for covariances. The 6 x 6 block order is
    [linear; angular], the angular part read as a small rotation about the
    fixed axes of the frame (as in ``geometry_msgs/PoseWithCovariance``).

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import frames
    >>> P = np.array([[1.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 3.0]])
    >>> frames.covariance_to_frame(P, kind="world", frame="ENU")
    array([[2. , 0.5, 0. ],
           [0.5, 1. , 0. ],
           [0. , 0. , 3. ]])
    """
    return _convert_covariance(P, kind, frame, body, to=True)


def covariance_from_frame(
    P: ArrayLike, *, kind: str, frame: str = "NED", body: str = "FRD"
) -> NDArray[np.float64]:
    """Convert a covariance from (``frame``, ``body``) back to NED/FRD, the inverse of `covariance_to_frame`.

    Parameters
    ----------
    P : array_like
        Covariance in the given frame, shape (..., n, n) with n = 3 or 6.
    kind, frame, body
        As in `covariance_to_frame`.

    Returns
    -------
    numpy.ndarray
        ``T^T P T``, the covariance in NED/FRD.

    Raises
    ------
    ValueError, TypeError
        As in `covariance_to_frame`.

    References
    ----------
    .. [1] REP-103, "Axis Orientation"; Fossen (2011), eq. 2.8, p. 20.

    Examples
    --------
    >>> import numpy as np
    >>> from more_transformations import frames
    >>> P = np.diag([2.0, 1.0, 3.0])
    >>> frames.covariance_from_frame(P, kind="world", frame="ENU")
    array([[1., 0., 0.],
           [0., 2., 0.],
           [0., 0., 3.]])
    """
    return _convert_covariance(P, kind, frame, body, to=False)


@overload
def yaw_to_enu(psi: float, *, unit: str = "rad") -> float: ...


@overload
def yaw_to_enu(psi: Sequence[float], *, unit: str = "rad") -> NDArray[np.float64]: ...


@overload
def yaw_to_enu(psi: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]: ...


def yaw_to_enu(psi: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]:
    """ENU yaw (counter-clockwise from east) of a NED heading ``psi`` (clockwise from north).

    Parameters
    ----------
    psi : float or array_like, shape (N,)
        Heading ``psi`` of a body in NED.
    unit : {"rad", "deg"}, optional
        Unit of ``psi`` and of the result.

    Returns
    -------
    float or numpy.ndarray
        ``ssa(pi/2 - psi)`` (``90 - psi`` for degrees), in (-pi, pi].

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    References
    ----------
    .. [1] REP-103, "Rotation Representation"; this is the yaw of
       `euler_to_enu_flu`, derived there.

    Examples
    --------
    >>> from more_transformations import frames
    >>> float(frames.yaw_to_enu(90.0, unit="deg"))
    0.0
    >>> float(frames.yaw_to_enu(0.0, unit="deg"))
    90.0
    """
    quarter = 90.0 if unit == "deg" else np.pi / 2
    return _angles.ssa(quarter - _as_float(psi), unit=unit)


@overload
def yaw_from_enu(yaw: float, *, unit: str = "rad") -> float: ...


@overload
def yaw_from_enu(yaw: Sequence[float], *, unit: str = "rad") -> NDArray[np.float64]: ...


@overload
def yaw_from_enu(yaw: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]: ...


def yaw_from_enu(yaw: ArrayLike, *, unit: str = "rad") -> float | NDArray[np.float64]:
    """NED heading of an ENU yaw, the inverse of `yaw_to_enu`.

    Parameters
    ----------
    yaw : float or array_like, shape (N,)
        Yaw in ENU.
    unit : {"rad", "deg"}, optional
        Unit of ``yaw`` and of the result.

    Returns
    -------
    float or numpy.ndarray
        ``ssa(pi/2 - yaw)`` (``90 - yaw`` for degrees); the map is its own
        inverse.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    References
    ----------
    .. [1] REP-103, "Rotation Representation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> float(frames.yaw_from_enu(90.0, unit="deg"))
    0.0
    """
    return yaw_to_enu(yaw, unit=unit)


@overload
def euler_to_enu_flu(
    phi: float, theta: float, psi: float, *, unit: str = "rad"
) -> tuple[float, float, float]: ...


@overload
def euler_to_enu_flu(
    phi: ArrayLike, theta: ArrayLike, psi: ArrayLike, *, unit: str = "rad"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]: ...


def euler_to_enu_flu(
    phi: ArrayLike, theta: ArrayLike, psi: ArrayLike, *, unit: str = "rad"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]:
    """ZYX Euler angles of BODY(FRD) to NED as those of BODY(FLU) to ENU.

    Parameters
    ----------
    phi, theta, psi : float or array_like, shape (N,)
        Roll, pitch and yaw in NED/FRD.
    unit : {"rad", "deg"}, optional
        Unit of the angles and of the result.

    Returns
    -------
    roll, pitch, yaw : float or numpy.ndarray, shape (N,)
        ``(ssa(phi), -theta, ssa(pi/2 - psi))`` (``90 - psi`` for degrees),
        broadcast against each other like the arguments of any other
        function of the library. Roll and yaw are in (-pi, pi], as the
        angles of ``to_frame(..., kind="euler")``.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    Notes
    -----
    With ``R_NED_ENU = Rx(pi) Rz(-pi/2)`` and ``R_FRD_FLU = Rx(pi)``,

    ``R_NED_ENU Rz(psi) Ry(theta) Rx(phi) R_FRD_FLU
    = Rx(pi) Rz(psi - pi/2) Ry(theta) Rx(phi) Rx(pi)``,

    and since ``Rx(pi) Rx(pi) = I`` and ``Rx(pi) Rz(a) Rx(pi) = Rz(-a)``,
    ``Rx(pi) Ry(b) Rx(pi) = Ry(-b)``, ``Rx(pi) Rx(c) Rx(pi) = Rx(c)``, the
    product is ``Rz(pi/2 - psi) Ry(-theta) Rx(phi)``. These are ZYX angles
    in the usual ranges (``theta`` in [-pi/2, pi/2]), so no gimbal-lock case
    arises: the angles stay continuous through ``theta = +-pi/2``, where
    ``to_frame(..., kind="euler", frame="ENU", body="FLU")`` switches to
    ``phi = 0`` and an equivalent set. Everywhere else the two agree.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> tuple(float(a) for a in frames.euler_to_enu_flu(10.0, 20.0, 30.0, unit="deg"))
    (10.0, -20.0, 60.0)
    """
    phi, theta, psi = np.broadcast_arrays(*(_as_float(a) for a in (phi, theta, psi)))
    return (
        cast("NDArray[np.float64]", _angles.ssa(phi, unit=unit))[()],
        -theta[()],
        cast("NDArray[np.float64]", yaw_to_enu(psi, unit=unit))[()],
    )


@overload
def euler_from_enu_flu(
    roll: float, pitch: float, yaw: float, *, unit: str = "rad"
) -> tuple[float, float, float]: ...


@overload
def euler_from_enu_flu(
    roll: ArrayLike, pitch: ArrayLike, yaw: ArrayLike, *, unit: str = "rad"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]: ...


def euler_from_enu_flu(
    roll: ArrayLike, pitch: ArrayLike, yaw: ArrayLike, *, unit: str = "rad"
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64], float | NDArray[np.float64]]:
    """ZYX Euler angles of BODY(FLU) to ENU as those of BODY(FRD) to NED; the inverse of `euler_to_enu_flu`.

    Parameters
    ----------
    roll, pitch, yaw : float or array_like, shape (N,)
        Euler angles in ENU/FLU.
    unit : {"rad", "deg"}, optional
        Unit of the angles and of the result.

    Returns
    -------
    phi, theta, psi : float or numpy.ndarray, shape (N,)
        ``(ssa(roll), -pitch, ssa(pi/2 - yaw))``; the map is its own inverse.

    Raises
    ------
    ValueError
        If ``unit`` is neither ``"rad"`` nor ``"deg"``.

    References
    ----------
    .. [1] Fossen (2011), eqs. 2.16, 2.18, p. 22; REP-103, "Axis Orientation".

    Examples
    --------
    >>> from more_transformations import frames
    >>> tuple(float(a) for a in frames.euler_from_enu_flu(10.0, -20.0, 60.0, unit="deg"))
    (10.0, 20.0, 30.0)
    """
    return euler_to_enu_flu(roll, pitch, yaw, unit=unit)


class Frames:
    """Namespace of the functions of `more_transformations.frames`."""

    frame_name = staticmethod(frame_name)
    ned_to_enu = staticmethod(ned_to_enu)
    enu_to_ned = staticmethod(enu_to_ned)
    frd_to_flu = staticmethod(frd_to_flu)
    flu_to_frd = staticmethod(flu_to_frd)
    R_to_enu_flu = staticmethod(R_to_enu_flu)
    R_from_enu_flu = staticmethod(R_from_enu_flu)
    q_to_enu_flu = staticmethod(q_to_enu_flu)
    q_from_enu_flu = staticmethod(q_from_enu_flu)
    R_world = staticmethod(R_world)
    R_body = staticmethod(R_body)
    to_frame = staticmethod(to_frame)
    from_frame = staticmethod(from_frame)
    covariance_to_frame = staticmethod(covariance_to_frame)
    covariance_from_frame = staticmethod(covariance_from_frame)
    yaw_to_enu = staticmethod(yaw_to_enu)
    yaw_from_enu = staticmethod(yaw_from_enu)
    euler_to_enu_flu = staticmethod(euler_to_enu_flu)
    euler_from_enu_flu = staticmethod(euler_from_enu_flu)
