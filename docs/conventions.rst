Conventions
===========

Frames
------

The world frame is NED (north, east, down) or ENU (east, north, up). The body
frame is FRD (forward, right, down) or FLU (forward, left, up), as in ROS
REP-103. Functions that take a ``frame`` or ``body`` argument accept
``"NED"``, ``"ENU"``, ``"FRD"`` and ``"FLU"`` in any case, except
``frames.to_frame``, ``from_frame``, ``covariance_to_frame``,
``covariance_from_frame``, ``R_world`` and ``R_body``, which accept any
right-handed triad (below). A direction that is fixed is part of the function
name, for example ``euler.body_to_ned``.

Marine and robotics frames
--------------------------

Every conversion goes through NED/FRD: ``frames.to_frame(x, kind=..., frame=...,
body=...)`` takes a quantity from NED/FRD into any right-handed world triad and
body triad, and ``frames.from_frame`` with the same arguments is its inverse.
A triad is three letters naming the directions of its x, y and z axes: N, E, S,
W, U, D for a world frame and F, B, R, L, U, D (forward, backward, right, left,
up, down) for a body. ``frames.R_world(frame)`` and ``frames.R_body(body)`` give
the axis matrices, ``v_frame = R_world(frame) @ v_ned``. A repeated axis line or
a left-handed triad raises ``ValueError``, a triad that is not a string
``TypeError``. Nothing is inferred: ``frame="ENU"`` leaves ``body="FRD"``.

.. list-table::
   :header-rows: 1

   * - Triad
     - x, y, z
     - Use
   * - ``NED``
     - north, east, down
     - marine world frame (Fossen 2011)
   * - ``ENU``
     - east, north, up
     - REP-103 short-range geographic frame; REP-105 default for an
       earth-referenced ``map``. An ``odom`` frame has no fixed axes in REP-105
   * - ``FRD``
     - forward, right, down
     - marine body frame
   * - ``FLU``
     - forward, left, up
     - ROS body frame (``base_link``, REP-103)
   * - ``RDF``
     - right, down, forward
     - camera optical frame (REP-103, "_optical" suffix)

Kinds: ``world`` and ``body`` vectors (3, or 6 for [linear; angular]),
``rotation`` (``R_bn`` becomes ``Rw R_bn Rb^T``), ``quat`` (scalar first),
``euler`` (ZYX). ``kind`` is lower case and has no default. A covariance of a
vector has its own functions, ``frames.covariance_to_frame`` and
``covariance_from_frame`` (``T P T^T`` and ``T^T P T``, ``kind`` ``"world"`` or
``"body"``, shape (3, 3), (6, 6) or a batch of them); a (3, 3) or (6, 6) array
given to ``to_frame`` is read as rows. A covariance of a rotation, quaternion
or Euler angles is refused: it needs the Jacobian at the state.

``from_frame(to_frame(x))`` returns ``x`` for vectors and rotations. A
quaternion comes back with ``w >= 0``, so ``-q`` returns as ``q``. Euler angles
come back re-wrapped to (-pi, pi] for roll and yaw, and near gimbal lock of the
new pair as a different but equivalent set. A triad can put a level vehicle
exactly at the lock: a body whose x axis is down, such as ``"DFR"``, has
``R'[2, 0] = 1`` at ``R_bn = I``. For ENU/FLU, ``frames.euler_to_enu_flu`` has
no lock. The CasADi layer returns column vectors, also for a row input.

ROS messages:

- ``nav_msgs/Odometry``: the pose and its covariance are in the frame
  ``header.frame_id`` (a world frame), the twist and its covariance
  in ``child_frame_id`` (the body). Convert the pose position with
  ``kind="world"``, the orientation with ``kind="quat"``, the twist with
  ``kind="body"``, the pose covariance with ``covariance_to_frame(kind="world")``
  and the twist covariance with ``kind="body"``. The message only says that the
  pose is "typically relative to a fixed world frame", and REP-105 gives no
  axes for ``odom``: ``frame="ENU"`` is right only if that frame is aligned
  east-north-up (a map referenced to the earth, or an odom frame aligned to
  east and north); an odom frame aligned to the start heading is not ENU. The
  6x6 pose covariance is read as position then a small rotation about the fixed
  X, Y, Z axes of the parent frame (``PoseWithCovariance``, "rotation about X
  axis ... fixed-axis representation"), which transforms like a stacked vector.
  A covariance stored as roll, pitch and yaw variances needs a different
  matrix, ``(phi, -theta, pi/2 - psi)`` for ENU/FLU, and is not handled here.
- ``sensor_msgs/Imu``: orientation (quaternion), angular velocity in rad/s and
  linear acceleration in m/s^2, each with a row-major 3x3 covariance about or
  along x, y, z. Rates and accelerations are in the sensor frame
  (``header.frame_id``), ``kind="body"`` with ``body`` the sensor axes.
  REP-145 (a Draft) defines the orientation as the sensor frame relative to the
  device's world frame: ENU, x east and y north, for an ENU-type device and
  NED, x north and y east, for an NED-type device (frame id ``imu_link_ned``),
  in both cases relative to magnetic north, with an arbitrary yaw when the
  device has no magnetometer. The user must know which world frame the driver
  uses: ``kind="quat"`` with ``frame="ENU"`` or ``"NED"`` accordingly. A
  covariance whose first element is ``-1`` marks the field as not provided
  (as the ``sensor_msgs`` Imu message defines it), and ``T P T^T`` would move that marker, so convert only the
  covariance blocks that are provided.
- Quaternions in messages are ordered ``(x, y, z, w)``; this package uses
  ``(w, x, y, z)``. Reorder with ``quaternion.to_xyzw`` and
  ``quaternion.from_xyzw``.

Heading and ENU yaw: a compass heading ``psi`` is zero at north and grows
clockwise; the ROS yaw is zero at east and grows counter-clockwise (REP-103,
"Rotation Representation"). They are related by ``yaw = ssa(pi/2 - psi)``:
``frames.yaw_to_enu`` and ``frames.yaw_from_enu``. For a full attitude,
``frames.euler_to_enu_flu`` gives ``(phi, -theta, pi/2 - psi)``, with roll and
yaw wrapped to (-pi, pi].

To convert between two frames that are neither NED nor FRD, apply ``from_frame``
with the first pair and then ``to_frame`` with the second::

   v_nwu = frames.to_frame(frames.from_frame(v_enu, kind="world", frame="ENU"),
                           kind="world", frame="NWU")

Sources: REP-103, *Standard Units of Measure and Coordinate Conventions*
(Axis Orientation, Suffix Frames, Rotation Representation); REP-105,
*Coordinate Frames for Mobile Platforms* (map and odom frames); REP-145
(Draft), *Conventions for IMU Sensor Drivers* (orientation); the message
definitions ``nav_msgs/Odometry``, ``sensor_msgs/Imu``,
``geometry_msgs/PoseWithCovariance`` and ``TwistWithCovariance`` in
``ros2/common_interfaces``.

Poses and sensor offsets
------------------------

A pose is the pair ``(p, R)``: the position ``p`` of a body in the world frame and
the rotation matrix ``R = R_bn`` from the body to the world frame. ``pose.compose``,
``pose.invert``, ``pose.interpolate`` and the pair ``pose.exp`` and ``pose.log``
(tangent vector ``[rho; phi]``) work on it. A sensor mounted at the body offset
``r`` (the lever arm) is at ``pose.transform_point(r, p, R_bn)`` in the world frame.
The covariance of a position is moved with ``linalg.transform_covariance(P, T)``,
which returns ``T P T^T`` symmetrised: ``T`` is the rotation matrix for a covariance
given in the body frame and wanted in the world frame, and a Jacobian for any other
linear map::

    p_sensor = pose.transform_point(r, p, R_bn)
    P_sensor = linalg.transform_covariance(P_r, R_bn)

Matrix form and adjoint
~~~~~~~~~~~~~~~~~~~~~~~

``pose.to_matrix(p, R)`` gives the 4 x 4 homogeneous matrix ``[[R, p], [0, 1]]`` and
``pose.from_matrix(T)`` returns ``(p, R)``, refusing a last row other than
``[0, 0, 0, 1]`` and a block that is not a rotation. ``pose.adjoint(p, R)`` is the
6 x 6 matrix that moves a twist ``[v; omega]`` from the body frame to the world
frame; a wrench ``[f; m]`` moves with ``pose.adjoint(*pose.invert(p, R)).T``.

>>> import numpy as np
>>> from more_transformations import pose, rotations
>>> p, R = np.array([1.0, 2.0, 3.0]), rotations.Rz(np.pi / 2)
>>> p2, R2 = pose.from_matrix(pose.to_matrix(p, R))
>>> bool(np.allclose(p2, p) and np.allclose(R2, R))
True
>>> twist_body = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
>>> (pose.adjoint(p, R) @ twist_body).round(6) + 0.0
array([0., 1., 0., 0., 0., 0.])

Worked examples
---------------

**glTF and graphics scenes (Y up).** glTF fixes a right-handed, Y-up system
and no east or north. Aligning its axes with geographic ones is a choice of the
application; the common one puts x east, y up and z south, the triad ``"EUS"``
used here. As a matrix from NED it is the ENU matrix turned by
:math:`-\pi/2` about x, which is how graphics and scene code write it:

>>> import numpy as np
>>> from more_transformations import frames, rotations
>>> np.allclose(frames.R_world("EUS"), rotations.Rx(-np.pi / 2) @ frames.R_world("ENU"))
True
>>> frames.R_world("EUS") + 0.0
array([[ 0.,  1.,  0.],
       [ 0.,  0., -1.],
       [-1.,  0.,  0.]])

**The three-degree-of-freedom Jacobian.** For the planar position and heading
``eta = (x, y, psi)`` and the body velocity ``nu = (u, v, r)``, :math:`\dot\eta = J(\psi)\nu`
with :math:`J(\psi)` the rotation about the vertical axis, ``rotations.Rz(psi)``:

>>> psi = np.pi / 2
>>> (rotations.Rz(psi) @ np.array([1.0, 0.0, 0.2])).round(6) + 0.0  # surge 1 m/s, heading east
array([0. , 1. , 0.2])

**Yaw from a ROS quaternion.** A ``geometry_msgs/Quaternion`` ``(x, y, z, w)`` in
ENU with an FLU body: reorder, convert to NED/FRD, take the ZYX Euler angles.
The third angle is the compass heading (clockwise from north); ``frames.yaw_to_enu``
turns it back into the ENU yaw. A body facing north has the ENU yaw :math:`\pi/2`:

>>> from more_transformations import quaternion
>>> msg = [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]  # x, y, z, w
>>> q_ned = frames.from_frame(quaternion.from_xyzw(msg), kind="quat", frame="ENU", body="FLU")
>>> roll, pitch, heading = quaternion.to_euler(q_ned)
>>> round(float(heading), 6) + 0.0
0.0
>>> round(float(frames.yaw_to_enu(heading)), 6)
1.570796

**Angular velocity from two attitudes.** For two attitudes ``R1`` and ``R2`` (body to
world) a time ``dt`` apart, ``R1.T @ R2`` maps coordinates from body 2 into body 1.
Its rotation vector divided by ``dt`` is the equivalent constant body rate over the
interval, in the axes of the first body, valid for a small ``dt``:

>>> R1, R2 = rotations.Rz(0.30), rotations.Rz(0.31)
>>> (rotations.to_rotation_vector(R1.T @ R2) / 0.1).round(6) + 0.0
array([0. , 0. , 0.1])

Angles
------

- Wrapped angles are in :math:`(-\pi, \pi]`: :math:`\pi` is included and
  :math:`-\pi` is not (``angles.ssa``).
- Headings and courses in :math:`[0, 2\pi)` use ``angles.wrap_0_2pi``.
- Euler angles are ZYX (roll, pitch, yaw), as in Fossen (2011), section 2.2.

Quaternions
-----------

Quaternions are unit quaternions in the order ``(w, x, y, z)``. Libraries that
store ``(x, y, z, w)``, such as ROS messages, are reached with
``quaternion.to_xyzw`` and ``quaternion.from_xyzw``.

Units
-----

Lengths are in metres. ``unit=`` is a keyword-only argument. Geodetic angles
(latitude, longitude, bearings and the magnetic declination in the ``ecef``,
``flat_earth``, ``geodesic``, ``utm``, ``magnetic`` and ``geoid`` modules) default to
``"deg"``; every other angle defaults to ``"rad"``. Argument names carry no
unit suffix: ``lat``, not ``lat_deg``.

Argument order
--------------

Latitude and longitude are always ``(lat, lon, h)``. The point comes first and
the reference after it, and the reference arguments are always named
``lat0, lon0, h0``::

   ecef.llh_to_ned(lat, lon, h, lat0, lon0, h0)

References
----------

A function that implements a published equation cites it in a References
section, with the equation and page numbers, and a CasADi function carries the
References of its NumPy twin. A function that only renames, reorders, converts
a format or checks a property (frame names and axis swaps,
degree-minute-second conversion, symmetry and definiteness checks, the
``xyzw`` reorder, ``safe_inverse``) has no References section.

Kernels, NumPy and CasADi
-------------------------

- ``more_transformations.<module>`` is the NumPy layer. One function serves a
  single input and a batch: ``Rx(0.3)`` has shape (3, 3) and ``Rx(a)`` for N
  angles has shape (N, 3, 3). The components are on the last axis: a vector is
  (3,) or (N, 3), a quaternion (4,) or (N, 4), a 6-vector (6,) or (N, 6), a
  matrix (3, 3) or (N, 3, 3). Scalar arguments are () or (N,) and broadcast
  against the batch, so a reference point can stay a scalar. A function that
  returns several scalars returns a tuple of (N,) arrays for a batch, and a
  forward conversion such as ``ecef.llh_to_ecef`` returns (N, 3), never (3, N).
  A single input gives the single-shaped result. The functions that solve one
  problem from many samples (``quaternion.mean``, ``angles.circular_mean``,
  ``attitude_determination.quest`` and ``pose_from_markers``) and the
  calendar-date function ``magnetic.decimal_year`` take one problem per call.
- ``more_transformations.casadi.<module>`` is the CasADi layer with the same
  names (see :doc:`casadi`).
- ``more_transformations.kernels`` holds plain float-in, tuple-out functions
  that Numba compiles (see :doc:`kernels`).
