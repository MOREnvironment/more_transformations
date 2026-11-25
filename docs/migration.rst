Coming from 0.x
===============

Version 1.0 has new module and function names, and the old ones are gone. The
tables below give the 0.x name for each 1.0 name. A name is not always the
whole change: where a call also changes its arguments or its result, the
recipes after the table give the full 0.x call, the 1.0 call and the adapter
of the result. In the recipes ``np`` is numpy and ``ca`` is casadi; every
recipe was run against 0.6.0 and agrees with it to rounding.

Argument order and units changed with the names: a point comes before its
reference, ``(lat, lon, h)`` replaces ``(lon, lat, h)``, options are
keyword-only, and in the geodetic modules every angle, bearings and the
declination included, is in degrees unless ``unit="rad"`` is given. ``unit``
applies to all the angles of a call, the positions as well as the bearing, so
a radian bearing next to degree positions is converted by hand, as in the
recipes of ``ecef`` and ``geodesic``.

Every function takes one input or a batch, with the components on the last
axis (see :doc:`conventions`). The 0.x functions that already took arrays
returned them with the components on the first axis only in two places,
``ECEFNEDtransform.llh_to_ecef`` and ``ECEFFlatEarthTransforms.llh_to_flat``,
which gave ``(3, N)``; ``ecef.llh_to_ecef`` and ``flat_earth.llh_to_ned`` give
``(N, 3)``, as the recipes of ``ecef`` and ``flat_earth`` show.

Name map
--------

angles
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``angles.ssa``
     - ``kernels.ssa``, ``MatrixTransforms.wrap_euler(mode="pm_pi")``, ``ECEFFlatEarthTransforms.ssa``
   * - ``angles.wrap_0_2pi``
     - ``MatrixTransforms.wrap_euler(mode="0_2pi")``, ``kernels.wrap_0_2pi``
   * - ``angles.unwrap``
     - ``MatrixTransforms.unwrap_angle``
   * - ``angles.circular_mean``
     - ``MatrixTransforms.circular_mean``
   * - ``angles.course_of``
     - ``MatrixTransforms.course_of``
   * - ``angles.bearing_and_range(p, p0)``
     - ``MatrixTransforms.bearing_and_range(p_from, p_to)``; the points are reversed, ``p`` is the old ``p_to``

.. rubric:: Recipes

**Bearing and range: the points swap places.**

.. code-block:: python

    p_from = [1.0, 2.0, 0.5]
    p_to = [4.0, 6.0, 1.5]

    # 0.x
    from more_transformations import MatrixTransforms
    bearing, rng = MatrixTransforms.bearing_and_range(p_from, p_to)

    # 1.0
    from more_transformations import angles
    bearing, rng = angles.bearing_and_range(p_to, p_from)

**Wrap selector.**

.. code-block:: python

    a = [3.5, -4.0, 7.0]

    # 0.x
    from more_transformations import MatrixTransforms
    w_pm = MatrixTransforms.wrap_euler(a)
    w_02 = MatrixTransforms.wrap_euler(a, mode="0_2pi")

    # 1.0
    from more_transformations import angles
    w_pm = angles.ssa(a)
    w_02 = angles.wrap_0_2pi(a)

rotations
~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``rotations.Rx``, ``Ry``, ``Rz``
     - ``Rx``, ``Ry``, ``Rz`` and the ``*_batch`` forms
   * - ``rotations.skew``, ``vex``, ``H_matrix``
     - the ``MatrixTransforms`` methods of the same names
   * - ``rotations.from_rotation_vector``, ``to_rotation_vector``, ``angle_axis``, ``normalize``
     - ``EulerNEDBodyTransforms.so3_exp``, ``so3_log``, ``angle_axis``, ``normalize_R``; ``normalize`` has the same options

.. rubric:: Recipes

**The SO(3) tools are in rotations.**

.. code-block:: python

    w = np.array([0.1, -0.2, 0.3])

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    R = EulerNEDBodyTransforms.so3_exp(w)
    w2 = EulerNEDBodyTransforms.so3_log(R)
    theta, axis = EulerNEDBodyTransforms.angle_axis(R)
    R_n = EulerNEDBodyTransforms.normalize_R(R * 1.001, step=0)

    # 1.0
    from more_transformations import rotations
    R = rotations.from_rotation_vector(w)
    w2 = rotations.to_rotation_vector(R)
    theta, axis = rotations.angle_axis(R)
    R_n = rotations.normalize(R * 1.001, step=0)

euler
~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``euler.R_bn(phi, theta, psi)``
     - ``EulerNEDBodyTransforms.R_bn``, ``R_fossen``, ``R_bn_batch``; ``MatrixTransforms.Rzyx``, ``Rzyx_explicit`` (one angle vector) and ``Rzyx_batch`` (an ``(N, 3)`` array) become three scalar or three column arguments
   * - ``euler.R_nb``
     - ``EulerNEDBodyTransforms.R_nb``
   * - ``euler.R_bn_row3``
     - ``MatrixTransforms.Rzyx_row3``
   * - ``euler.from_R_bn``
     - ``euler_from_R_bn``, which returned an array and now returns a tuple; ``euler_from_R_nb(R)`` becomes ``from_R_bn(R.T)``
   * - ``euler.body_to_ned``, ``ned_to_body``
     - ``convert_vec(v, src, dst, angles=, eta=)``; the direction selects the function and the three angles are unpacked
   * - ``euler.T_euler``, ``T_euler_inv``
     - ``T_euler``, ``T_euler_fossen``, ``T_euler_inv``, ``T_euler_inv_fossen``, the kernel batch forms
   * - ``euler.J_body_to_eta``, ``J_eta_to_body``
     - ``J_body_to_eta(..., inverse=)``, ``J_eta_to_body``, which returned ``(J, R, T)``; take the first result
   * - ``euler.eta_dot``, ``nu_from_eta_dot``
     - ``body_to_ned_kinematics``, ``ned_to_body_kinematics``
   * - ``euler.R_bn_dot``
     - the method of the same name, without ``mode``
   * - ``euler.integrate_R_bn(R, nu, dt)``
     - ``integrate_R_bn(eta, nu_body, dt)``; the matrix ``R_bn(*eta[3:6])`` and the angular rate ``nu[3:6]`` replace the pose and the twist

.. rubric:: Recipes

**Rotation matrix from an angle vector, and from a batch of rows.**

.. code-block:: python

    eta = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    rows = np.array([[0.1, 0.2, 0.3], [-0.4, 0.5, -0.6]])

    # 0.x
    from more_transformations import MatrixTransforms
    R = MatrixTransforms.Rzyx(eta[3:6])
    Rs = MatrixTransforms.Rzyx_batch(rows)

    # 1.0
    from more_transformations import euler
    R = euler.R_bn(*eta[3:6])
    Rs = euler.R_bn(rows[:, 0], rows[:, 1], rows[:, 2])

**Euler angles from a rotation matrix: a tuple, not an array.**

.. code-block:: python

    R = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]) @ np.array([[1.0, 0.0, 0.0], [0.0, 0.9, -0.43588989435406733], [0.0, 0.43588989435406733, 0.9]])

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    angles_bn = EulerNEDBodyTransforms.euler_from_R_bn(R)
    angles_nb = EulerNEDBodyTransforms.euler_from_R_nb(R)

    # 1.0
    from more_transformations import euler
    angles_bn = np.array(euler.from_R_bn(R))
    angles_nb = np.array(euler.from_R_bn(R.T))

**Vector conversion: the direction picks the function, the angles are unpacked.**

.. code-block:: python

    v = np.array([1.0, 2.0, 3.0])
    eta = np.array([0.0, 0.0, 0.0, 0.1, -0.2, 0.3])

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    v_ned = EulerNEDBodyTransforms.convert_vec(v, "body", "ned", angles=(0.1, -0.2, 0.3))
    v_body = EulerNEDBodyTransforms.convert_vec(v, "ned", "body", eta=eta)

    # 1.0
    from more_transformations import euler
    v_ned = euler.body_to_ned(v, 0.1, -0.2, 0.3)
    v_body = euler.ned_to_body(v, *eta[3:6])

**Jacobians: a single matrix, not the triple (J, R, T).**

.. code-block:: python

    phi, theta, psi = 0.1, -0.2, 0.3

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    J, _, _ = EulerNEDBodyTransforms.J_body_to_eta(phi, theta, psi)
    J_inv, _, _ = EulerNEDBodyTransforms.J_body_to_eta(phi, theta, psi, inverse=True)
    J_inv2, _, _ = EulerNEDBodyTransforms.J_eta_to_body(phi, theta, psi)

    # 1.0
    from more_transformations import euler
    J = euler.J_body_to_eta(phi, theta, psi)
    J_inv = euler.J_eta_to_body(phi, theta, psi)
    J_inv2 = euler.J_eta_to_body(phi, theta, psi)

**Rotation step: the old call took the pose, the new one takes the matrix and the rate.**

.. code-block:: python

    eta = np.array([0.0, 0.0, 0.0, 0.1, -0.2, 0.3])
    nu = np.array([1.0, 0.0, 0.0, 0.05, -0.02, 0.1])
    dt = 0.1

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    R_next = EulerNEDBodyTransforms.integrate_R_bn(eta, nu, dt)

    # 1.0
    from more_transformations import euler
    R_next = euler.integrate_R_bn(euler.R_bn(*eta[3:6]), nu[3:6], dt)

**Renamed kinematics.**

.. code-block:: python

    eta = np.array([0.0, 0.0, 0.0, 0.1, -0.2, 0.3])
    nu = np.array([1.0, 0.5, 0.0, 0.05, -0.02, 0.1])

    # 0.x
    from more_transformations import EulerNEDBodyTransforms
    rates = EulerNEDBodyTransforms.body_to_ned_kinematics(eta, nu)
    nu_back = EulerNEDBodyTransforms.ned_to_body_kinematics(eta, rates)

    # 1.0
    from more_transformations import euler
    rates = euler.eta_dot(eta, nu)
    nu_back = euler.nu_from_eta_dot(eta, rates)

quaternion
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``quaternion.normalize``
     - ``normalize_q``
   * - ``quaternion.conjugate``, ``multiply``
     - ``conjugate``, ``multiply``
   * - ``quaternion.between_vectors``
     - ``q_between_vectors``
   * - ``quaternion.R_bn``
     - ``R_from_q``, ``R_from_q_explicit``, ``R_bn_quat``
   * - ``quaternion.R_nb``
     - ``R_nb_quat``
   * - ``quaternion.from_R_bn``
     - ``q_from_R``
   * - ``quaternion.from_euler``
     - ``EulerQuaternionTransforms.euler_to_quaternion``, ``euler_to_quaternion_fossen``
   * - ``quaternion.to_euler``
     - ``EulerQuaternionTransforms.quaternion_to_euler``, ``quaternion_to_euler_fossen``
   * - ``quaternion.body_to_ned``, ``ned_to_body``
     - ``convert_vec_quat(v, q, src, dst)``
   * - ``quaternion.T_quat``
     - ``T_quat``, ``T_quat_explicit``
   * - ``quaternion.q_dot``
     - ``q_dot``; the argument ``omega_b`` is now ``omega``
   * - ``quaternion.integrate``
     - ``integrate_discrete(q, omega_b, h)``; ``h`` is now ``dt``
   * - ``quaternion.from_rotation_vector``, ``to_rotation_vector``, ``slerp``
     - the same names
   * - ``quaternion.from_double_gibbs``
     - ``from_double_gibbs_vector``
   * - ``quaternion.mean``
     - ``mean_quaternion``
   * - ``quaternion.J_body_to_eta``, ``J_eta_to_body``
     - ``J_body_to_eta_quat``, which returned a triple in the forward direction (take the first result), ``J_eta_to_body_quat`` and ``J_body_to_eta_quat(q, inverse=True)``, which return the matrix
   * - ``quaternion.eta_dot``, ``nu_from_eta_dot``
     - ``body_to_ned_kinematics_quat``, ``ned_to_body_kinematics_quat``; the quaternion argument is called ``eta`` and may be the quaternion alone or the pose of seven numbers
   * - ``quaternion.normalization_feedback``
     - ``normalize_feedback(γ=)``; the argument is now ``gamma``
   * - ``quaternion.to_xyzw``, ``from_xyzw``
     - ``FrameConventions.quat_wxyz_to_xyzw``, ``quat_xyzw_to_wxyz``

.. rubric:: Recipes

**Quaternion Jacobians: forward is a triple, inverse already a matrix.**

.. code-block:: python

    q = np.array([0.9, 0.1, 0.2, 0.3])
    q = q / np.linalg.norm(q)

    # 0.x
    from more_transformations import QuatNEDBodyTransforms
    J, _, _ = QuatNEDBodyTransforms.J_body_to_eta_quat(q)
    J_inv = QuatNEDBodyTransforms.J_body_to_eta_quat(q, inverse=True)
    J_inv2 = QuatNEDBodyTransforms.J_eta_to_body_quat(q)

    # 1.0
    from more_transformations import quaternion
    J = quaternion.J_body_to_eta(q)
    J_inv = quaternion.J_eta_to_body(q)
    J_inv2 = quaternion.J_eta_to_body(q)

**Renamed arguments and functions.**

.. code-block:: python

    q = np.array([0.9, 0.1, 0.2, 0.3])
    q = q / np.linalg.norm(q)
    w = np.array([0.05, -0.02, 0.1])
    v = np.array([1.0, 2.0, 3.0])
    nu = np.array([1.0, 0.5, 0.0, 0.05, -0.02, 0.1])

    # 0.x
    from more_transformations import QuatNEDBodyTransforms
    q_next = QuatNEDBodyTransforms.integrate_discrete(q, w, 0.1)
    q_fb = QuatNEDBodyTransforms.normalize_feedback(q, w, γ=50.0)
    v_ned = QuatNEDBodyTransforms.convert_vec_quat(v, q, "body", "ned")
    v_body = QuatNEDBodyTransforms.convert_vec_quat(v, q, "ned", "body")
    rates = QuatNEDBodyTransforms.body_to_ned_kinematics_quat(q, nu)

    # 1.0
    from more_transformations import quaternion
    q_next = quaternion.integrate(q, w, 0.1)
    q_fb = quaternion.normalization_feedback(q, w, gamma=50.0)
    v_ned = quaternion.body_to_ned(v, q)
    v_body = quaternion.ned_to_body(v, q)
    rates = quaternion.eta_dot(q, nu)

ecef and flat_earth
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``ecef.llh_to_ecef``, ``ecef_to_llh``
     - ``ECEFNEDtransform.llh_to_ecef``, ``ecef_to_llh``; for arrays ``llh_to_ecef`` returns one row per point, shape ``(N, 3)``, where it returned ``(3, N)``
   * - ``ecef.R_ned_ecef``, ``R_ecef_ned``
     - ``ned_to_ecef_matrix``, ``ecef_to_ned_matrix``
   * - ``ecef.ecef_to_ned``, ``ned_to_ecef``
     - the same names; the reference arguments are ``lat0, lon0, h0``
   * - ``ecef.llh_to_ned``
     - ``LocalGeodesy.displacement`` (the point first, the reference second)
   * - ``ecef.ned_to_llh``
     - ``LocalGeodesy.displace`` (the offset first, the reference second; the down offset has no default, pass ``0.0``)
   * - ``ecef.llh_to_enu``, ``enu_to_llh``
     - ``LocalGeodesy.llh_to_enu``, ``enu_to_llh`` (the point or offset first, the reference second; pass ``0.0`` for an omitted up offset)
   * - ``ecef.bearing_and_range(lat, lon, lat0, lon0)``
     - ``LocalGeodesy.ne_bearing_and_range(lat1, lon1, lat2, lon2)``; the points are reversed and the bearing is in degrees where it was in radians
   * - ``ecef.gravity``, ``earth_rate_ned``
     - ``ECEFNEDtransform.gravity``, ``earth_rate_ned``
   * - ``ecef.radii_of_curvature``
     - ``ECEFFlatEarthTransforms.radii_of_curvature(lat_rad)``; the latitude is in degrees unless ``unit="rad"``, and the two results are swapped, ``(R_N, R_M)`` replacing ``(R_M, R_N)``
   * - ``flat_earth.llh_to_ned``
     - ``ECEFFlatEarthTransforms.llh_to_flat(lon, lat, ...)``; longitude and latitude swap in the point and in the reference; for arrays the result is ``(N, 3)``, where it was ``(3, N)``
   * - ``flat_earth.ned_to_llh``
     - ``ECEFFlatEarthTransforms.flat_to_llh`` (returned ``lon, lat, h``; the reference swaps too)
   * - ``flat_earth.llh_to_enu``, ``enu_to_llh``
     - ``llh_to_flat_enu``, ``flat_enu_to_llh``, with the same swaps

.. rubric:: Recipes

**Point and reference swap places; offsets come before the reference.**

.. code-block:: python

    lat0, lon0, h0 = 63.40, 10.40, 5.0
    lat, lon, h = 63.50, 10.60, 20.0
    n, e, d = 120.0, -80.0, 4.0
    u = 3.0

    # 0.x
    from more_transformations import LocalGeodesy
    ned = LocalGeodesy.displacement(lat0, lon0, h0, lat, lon, h)
    enu = LocalGeodesy.llh_to_enu(lat0, lon0, h0, lat, lon, h)
    p1 = LocalGeodesy.displace(lat0, lon0, h0, n, e, d)
    p2 = LocalGeodesy.displace(lat0, lon0, h0, n, e)
    p3 = LocalGeodesy.enu_to_llh(lat0, lon0, h0, e, n, u)
    p4 = LocalGeodesy.enu_to_llh(lat0, lon0, h0, e, n)

    # 1.0
    from more_transformations import ecef
    ned = ecef.llh_to_ned(lat, lon, h, lat0, lon0, h0)
    enu = ecef.llh_to_enu(lat, lon, h, lat0, lon0, h0)
    p1 = ecef.ned_to_llh(n, e, d, lat0, lon0, h0)
    p2 = ecef.ned_to_llh(n, e, 0.0, lat0, lon0, h0)
    p3 = ecef.enu_to_llh(e, n, u, lat0, lon0, h0)
    p4 = ecef.enu_to_llh(e, n, 0.0, lat0, lon0, h0)

**Bearing in radians from the first point to the second, range in metres.**

.. code-block:: python

    lat1, lon1 = 63.40, 10.40
    lat2, lon2 = 63.50, 10.10

    # 0.x
    from more_transformations import LocalGeodesy
    bearing, rng = LocalGeodesy.ne_bearing_and_range(lat1, lon1, lat2, lon2)

    # 1.0
    from more_transformations import ecef
    bearing_deg, rng = ecef.bearing_and_range(lat2, lon2, lat1, lon1)
    bearing = np.radians(bearing_deg)

**Radii of curvature: radians in, the two radii swapped.**

.. code-block:: python

    lat_rad = 0.9

    # 0.x
    from more_transformations import ECEFFlatEarthTransforms
    RM, RN = ECEFFlatEarthTransforms.radii_of_curvature(lat_rad)

    # 1.0
    from more_transformations import ecef
    RN, RM = ecef.radii_of_curvature(lat_rad, unit="rad")

**A batch of positions: one row per point, not one column.**

.. code-block:: python

    lat = np.array([63.40, 63.45, 63.50, 63.55])
    lon = np.array([10.40, 10.45, 10.50, 10.55])
    h = np.array([0.0, 2.0, 5.0, 8.0])

    # 0.x
    from more_transformations import ECEFNEDtransform
    x, y, z = ECEFNEDtransform.llh_to_ecef(lat, lon, h)
    xyz = ECEFNEDtransform.llh_to_ecef(lat, lon, h)
    first_point = xyz[:, 0]

    # 1.0
    from more_transformations import ecef
    x, y, z = ecef.llh_to_ecef(lat, lon, h).T
    xyz = ecef.llh_to_ecef(lat, lon, h)
    first_point = xyz[0]

**Longitude and latitude swap places in the arguments and in the results.**

.. code-block:: python

    lat0, lon0, h0 = 63.40, 10.40, 5.0
    lat, lon, h = 63.50, 10.60, 20.0
    n, e, d = 120.0, -80.0, 4.0
    u = 3.0

    # 0.x
    from more_transformations import ECEFFlatEarthTransforms
    ned = ECEFFlatEarthTransforms.llh_to_flat(lon, lat, h, lon0, lat0, h0)
    enu = ECEFFlatEarthTransforms.llh_to_flat_enu(lon, lat, h, lon0, lat0, h0)
    lon_a, lat_a, h_a = ECEFFlatEarthTransforms.flat_to_llh(n, e, d, lon0, lat0, h0)
    lon_b, lat_b, h_b = ECEFFlatEarthTransforms.flat_enu_to_llh(e, n, u, lon0, lat0, h0)

    # 1.0
    from more_transformations import flat_earth
    ned = flat_earth.llh_to_ned(lat, lon, h, lat0, lon0, h0)
    enu = flat_earth.llh_to_enu(lat, lon, h, lat0, lon0, h0)
    lat_a, lon_a, h_a = flat_earth.ned_to_llh(n, e, d, lat0, lon0, h0)
    lat_b, lon_b, h_b = flat_earth.enu_to_llh(e, n, u, lat0, lon0, h0)

**A batch of flat-Earth positions: one row per point, not one column.**

.. code-block:: python

    lat = np.array([63.40, 63.45, 63.50])
    lon = np.array([10.40, 10.45, 10.50])
    h = np.array([0.0, 2.0, 5.0])
    lat0, lon0, h0 = 63.40, 10.40, 0.0

    # 0.x
    from more_transformations import ECEFFlatEarthTransforms
    n, e, d = ECEFFlatEarthTransforms.llh_to_flat(lon, lat, h, lon0, lat0, h0)
    ned = ECEFFlatEarthTransforms.llh_to_flat(lon, lat, h, lon0, lat0, h0)
    down = ned[2]

    # 1.0
    from more_transformations import flat_earth
    n, e, d = flat_earth.llh_to_ned(lat, lon, h, lat0, lon0, h0).T
    ned = flat_earth.llh_to_ned(lat, lon, h, lat0, lon0, h0)
    down = ned[:, 2]

frames
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``frames.ned_to_enu``, ``enu_to_ned``, ``frd_to_flu``, ``flu_to_frd``
     - the ``FrameConventions`` methods of the same names
   * - ``frames.R_to_enu_flu``, ``R_from_enu_flu``
     - ``rotation_ned_frd_to_enu_flu``, ``rotation_enu_flu_to_ned_frd``
   * - ``frames.q_to_enu_flu``, ``q_from_enu_flu``
     - ``quat_ned_frd_to_enu_flu``, ``quat_enu_flu_to_ned_frd``
   * - ``frames.to_frame(x, *, kind, frame="NED", body="FRD")``, ``from_frame``
     - ``FrameConventions.to_frame(x, frame, kind="world")``, ``FrameConventions.from_frame``; change by hand. ``kind`` has
       no default now and is keyword-only. The old ``"NED"`` was the identity for every kind. The old ``"ENU"`` meant ENU world
       and FLU body, so ``to_frame(x, "ENU", kind="body")`` is now ``to_frame(x, kind="body", body="FLU")``,
       ``to_frame(x, "ENU", kind="quat")`` is ``to_frame(x, kind="quat", frame="ENU", body="FLU")``, and the same holds for
       ``kind="rotation"``, which needs both ``frame`` and ``body``
   * - ``frames.covariance_to_frame(P, *, kind, frame, body)``, ``covariance_from_frame``
     - new; a covariance was not covered
   * - ``frames.R_world(frame)``, ``R_body(body)``
     - new; the axis matrix of any world triad (``"NED"``, ``"ENU"``, ``"NWU"``, ...) or body triad (``"FRD"``, ``"FLU"``, ...). ``frame_name`` and the old ``frame`` strings were limited to NED and ENU
   * - ``frames.yaw_to_enu``, ``yaw_from_enu``, ``euler_to_enu_flu``, ``euler_from_enu_flu``
     - new; the shortcuts for a heading, or for roll, pitch and yaw, between NED/FRD and ENU/FLU, which were ``to_frame`` calls through a rotation
   * - ``frames.frame_name``
     - the same name
   * - ``frames.R_NED_ENU``, ``R_FRD_FLU``
     - the same names; now read-only

.. rubric:: Recipes

**ENU was a world frame and a FLU body together.**

.. code-block:: python

    v = np.array([1.0, 2.0, 3.0])
    R = np.array([[0.8, -0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    q = np.array([0.9, 0.1, 0.2, 0.3])
    q = q / np.linalg.norm(q)

    # 0.x
    from more_transformations import FrameConventions
    v_w = FrameConventions.to_frame(v, "ENU")
    v_b = FrameConventions.to_frame(v, "ENU", kind="body")
    R_e = FrameConventions.to_frame(R, "ENU", kind="rotation")
    q_e = FrameConventions.to_frame(q, "ENU", kind="quat")
    q_n = FrameConventions.from_frame(q_e, "ENU", kind="quat")

    # 1.0
    from more_transformations import frames
    v_w = frames.to_frame(v, kind="world", frame="ENU")
    v_b = frames.to_frame(v, kind="body", body="FLU")
    R_e = frames.to_frame(R, kind="rotation", frame="ENU", body="FLU")
    q_e = frames.to_frame(q, kind="quat", frame="ENU", body="FLU")
    q_n = frames.from_frame(q_e, kind="quat", frame="ENU", body="FLU")

Other modules
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - New
     - Old
   * - ``rigid_body.*``
     - ``RigidBodyTransforms.*``
   * - ``attitude_determination.quest``
     - ``quest``
   * - ``attitude_determination.pose_from_markers``
     - ``quest_6dof``
   * - ``attitude_determination.roll_pitch_from_acc``
     - ``acc_to_roll_pitch``
   * - ``attitude_determination.roll_pitch_yaw_static``
     - ``static_roll_pitch_yaw``
   * - ``geodesic.bearing_and_range(lat, lon, lat0, lon0)``
     - ``geo_utils.distance_and_bearing(lat1, lon1, lat2, lon2)``; the points are reversed, the result order is reversed to ``(bearing, range)``, the bearing is in degrees where it was in radians, and ``wrap="positive"`` keeps the old interval [0, 2 pi) (the default is now (-180, 180])
   * - ``geodesic.destination``, ``dms_to_decimal``, ``decimal_to_dms``, ``decimal_to_dm``
     - ``geo_utils.*``; ``GeoMode`` becomes ``"sphere"`` or ``"wgs84"``, ``radius_m`` becomes ``radius``, and the bearing of ``destination`` is in degrees where it was in radians
   * - ``utm.from_llh``, ``to_llh``, ``distance``
     - ``UTM.from_wgs84``, ``to_wgs84``, ``distance``; ``north_hemisphere`` is ``north``, and the pair ``northing1``, ``northing2`` is ``northing``, ``northing0`` (and the same for the other fields)
   * - ``magnetic.field_ned``
     - no 0.x name: the field vector in NED [nT], the declination and the inclination
   * - ``magnetic.declination``
     - ``magnetic_declination``, which returned radians; the result is in degrees unless ``unit="rad"``, which also reads ``lat`` and ``lon`` as radians
   * - ``geoid.undulation``
     - no 0.x name: the EGM96 geoid undulation N [m], with ``h = H + N``
   * - ``linalg.*``
     - the ``MatrixTransforms`` methods of the same names

.. rubric:: Recipes

**Bearing and range: both points swap, the result order swaps, the bearing is in degrees.**

.. code-block:: python

    lat1, lon1 = 63.40, 10.40
    lat2, lon2 = 63.30, 10.00

    # 0.x
    from more_transformations.geo_utils import distance_and_bearing
    dist, bearing_rad = distance_and_bearing(lat1, lon1, lat2, lon2)
    dist_w, bearing_w = distance_and_bearing(lat1, lon1, lat2, lon2, model="wgs84")

    # 1.0
    from more_transformations import geodesic
    bearing_deg, dist = geodesic.bearing_and_range(lat2, lon2, lat1, lon1, wrap="positive")
    bearing_rad = np.radians(bearing_deg)
    bearing_deg_w, dist_w = geodesic.bearing_and_range(lat2, lon2, lat1, lon1, model="wgs84", wrap="positive")
    bearing_w = np.radians(bearing_deg_w)

**Destination: positions in degrees, the old bearing in radians becomes degrees.**

.. code-block:: python

    lat, lon = 63.40, 10.40
    bearing_rad = 1.0
    range_m = 1000.0

    # 0.x
    from more_transformations.geo_utils import destination
    p = destination(lat, lon, bearing_rad, range_m)
    p_w = destination(lat, lon, bearing_rad, range_m, model="wgs84", radius_m=6371000.0)

    # 1.0
    from more_transformations import geodesic
    p = geodesic.destination(lat, lon, np.degrees(bearing_rad), range_m)
    p_w = geodesic.destination(lat, lon, np.degrees(bearing_rad), range_m, model="wgs84", radius=6371000.0)

**Keyword names of the hemisphere and of the two points.**

.. code-block:: python

    lat, lon = 63.40, 10.40
    lat2, lon2 = 63.50, 10.60

    # 0.x
    from more_transformations import UTM
    northing, easting, zone, north = UTM.from_wgs84(lat, lon)
    n2, e2, z2, h2 = UTM.from_wgs84(lat2, lon2)
    back = UTM.to_wgs84(northing=northing, easting=easting, zone=zone, north_hemisphere=north)
    dist = UTM.distance(northing1=northing, easting1=easting, zone1=zone, north_hemisphere1=north,
                        northing2=n2, easting2=e2, zone2=z2, north_hemisphere2=h2)

    # 1.0
    from more_transformations import utm
    northing, easting, zone, north = utm.from_llh(lat, lon)
    n2, e2, z2, h2 = utm.from_llh(lat2, lon2)
    back = utm.to_llh(northing=northing, easting=easting, zone=zone, north=north)
    dist = utm.distance(northing=northing, easting=easting, zone=zone, north=north,
                        northing0=n2, easting0=e2, zone0=z2, north0=h2)

**Declination: degrees by default, radians in the old call.**

.. code-block:: python

    lat, lon = 63.40, 10.40

    # 0.x
    from more_transformations import magnetic_declination
    decl = magnetic_declination(lat, lon, 0.0, date=2025.5)

    # 1.0
    from more_transformations import magnetic
    decl = np.radians(magnetic.declination(lat, lon, 0.0, date=2025.5))


CasADi layer
------------

``more_transformations.more_casadi_transformations`` becomes
``more_transformations.casadi``, with the module and function names of the
NumPy layer (see the tables above, and :doc:`casadi` for the differences).

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Old
     - New
   * - ``MatrixTransforms.skew``, ``vex``, ``H_matrix``, ``Rx``, ``Ry``, ``Rz``
     - ``casadi.rotations.skew``, ``vex``, ``H_matrix``, ``Rx``, ``Ry``, ``Rz``
   * - ``MatrixTransforms.wrap_euler``, ``unwrap_angle``, ``circular_mean``, ``course_of``, ``bearing_and_range``
     - ``casadi.angles.ssa`` or ``wrap_0_2pi``, ``unwrap``, ``circular_mean``, ``course_of``, ``bearing_and_range``; as in NumPy, the points of ``bearing_and_range`` are reversed
   * - ``MatrixTransforms.symmetrize``, ``safe_inverse``
     - ``casadi.linalg.symmetrize``, ``safe_inverse``
   * - ``MatrixTransforms.Rzyx``, ``Rzyx_explicit``, ``Rzyx_row3``
     - ``casadi.euler.R_bn(phi, theta, psi)`` (the angle vector is unpacked into three scalars), ``R_bn_row3``
   * - ``EulerNEDBodyTransforms.*``
     - ``casadi.euler.*``; ``convert_vec`` becomes ``body_to_ned`` or ``ned_to_body``; ``J_body_to_eta`` and ``J_eta_to_body`` return J only, not ``(J, R, T)``; ``integrate_R_bn(R, nu, dt)`` takes the matrix ``R_bn(eta[3], eta[4], eta[5])`` and the angular rate ``nu[3:6]``; ``so3_exp``, ``so3_log``, ``angle_axis`` and ``normalize_R(R)`` (one step) are ``casadi.rotations.from_rotation_vector``, ``to_rotation_vector``, ``angle_axis`` and ``normalize``
   * - ``QuatNEDBodyTransforms.*``, ``EulerQuaternionTransforms.*``
     - ``casadi.quaternion.*``; the forward Jacobian ``J_body_to_eta_quat`` returned a triple, so take its first result
   * - ``ECEFNEDtransform.*``
     - ``casadi.ecef.*``; ``prime_vertical_radius(mu)`` of ``ecef_ned_transforms`` is the first result of ``casadi.ecef.radii_of_curvature(mu, unit="rad")``
   * - ``LocalGeodesy.displacement``, ``displace``, ``llh_to_enu``, ``enu_to_llh``, ``ne_bearing_and_range``
     - ``casadi.ecef.llh_to_ned``, ``ned_to_llh``, ``llh_to_enu``, ``enu_to_llh``, ``bearing_and_range``, all with the point first and the reference last, as in NumPy; the bearing of ``bearing_and_range`` is in degrees where it was in radians
   * - ``ECEFFlatEarthTransforms.*``
     - ``casadi.flat_earth.*`` with ``(lat, lon, h)`` in the arguments and in the results; ``radii_of_curvature(lat_rad)`` is ``casadi.ecef.radii_of_curvature(lat, unit="rad")`` with the two results swapped, ``(R_N, R_M)``; ``ssa`` is ``casadi.angles.ssa``
   * - ``FrameConventions.*``
     - ``casadi.frames.*``; the quaternion order helpers are ``casadi.quaternion.to_xyzw`` and ``from_xyzw``
   * - ``RigidBodyTransforms.*``
     - ``casadi.rigid_body.*``
   * - ``AttitudeDetermination.acc_to_roll_pitch``, ``static_roll_pitch_yaw``
     - ``casadi.attitude_determination.roll_pitch_from_acc``, ``roll_pitch_yaw_static``
   * - ``geo_utils.distance_and_bearing``, ``destination``, ``dms_to_decimal``
     - ``casadi.geodesic.bearing_and_range`` (both points swap, returns ``(bearing, range)`` with the bearing in degrees; ``wrap="positive"`` keeps the old [0, 2 pi) interval), ``destination`` (bearing in degrees, ``radius`` for ``radius_m``, sphere only), ``dms_to_decimal``
   * - ``UTM.from_wgs84``, ``to_wgs84``, ``distance``
     - ``casadi.utm.from_llh`` (needs ``zone``, returns ``(northing, easting)``), ``to_llh`` (``north`` for ``north_hemisphere``), ``distance``
   * - ``as_vector``, ``as_matrix``, ``floor_mod`` of ``matrix_transforms``
     - ``casadi.utils.as_vector``, ``as_matrix``, ``floor_mod``
   * - ``Parameter``, ``unset``, ``is_unset``, ``symbols``, ``check_values``, ``freeze``, ``compose``, ``check_symmetric_positive_definite``
     - the same names in ``casadi.parameters``

.. rubric:: Recipes

**Rzyx takes the three angles; Euler Jacobians are a single matrix; the rotation step takes R.**

.. code-block:: python

    eta = ca.DM([0.0, 0.0, 0.0, 0.1, -0.2, 0.3])
    nu = ca.DM([1.0, 0.0, 0.0, 0.05, -0.02, 0.1])
    dt = 0.1

    # 0.x
    from more_transformations.more_casadi_transformations import MatrixTransforms, EulerNEDBodyTransforms
    R = MatrixTransforms.Rzyx(eta[3:6])
    J, _, _ = EulerNEDBodyTransforms.J_body_to_eta(eta[3], eta[4], eta[5])
    J_inv, _, _ = EulerNEDBodyTransforms.J_eta_to_body(eta[3], eta[4], eta[5])
    R_next = EulerNEDBodyTransforms.integrate_R_bn(eta, nu, dt)

    # 1.0
    from more_transformations.casadi import euler
    R = euler.R_bn(eta[3], eta[4], eta[5])
    J = euler.J_body_to_eta(eta[3], eta[4], eta[5])
    J_inv = euler.J_eta_to_body(eta[3], eta[4], eta[5])
    R_next = euler.integrate_R_bn(R, nu[3:6], dt)

**The SO(3) tools are in casadi.rotations.**

.. code-block:: python

    w = ca.DM([0.1, -0.2, 0.3])

    # 0.x
    from more_transformations.more_casadi_transformations import EulerNEDBodyTransforms
    R = EulerNEDBodyTransforms.so3_exp(w)
    w2 = EulerNEDBodyTransforms.so3_log(R)
    R_n = EulerNEDBodyTransforms.normalize_R(R * 1.001)

    # 1.0
    from more_transformations.casadi import rotations
    R = rotations.from_rotation_vector(w)
    w2 = rotations.to_rotation_vector(R)
    R_n = rotations.normalize(R * 1.001)

**Curvature radii: radians in, the prime vertical radius is the first result.**

.. code-block:: python

    mu = 0.9

    # 0.x
    from more_transformations.more_casadi_transformations import ECEFFlatEarthTransforms
    from more_transformations.more_casadi_transformations.ecef_ned_transforms import prime_vertical_radius
    RM, RN = ECEFFlatEarthTransforms.radii_of_curvature(mu)
    N = prime_vertical_radius(mu)

    # 1.0
    from more_transformations.casadi import ecef
    RN, RM = ecef.radii_of_curvature(mu, unit="rad")
    N = RN

**Local geodesy: point first, reference last, bearing in degrees.**

.. code-block:: python

    lat0, lon0, h0 = 63.40, 10.40, 5.0
    lat, lon, h = 63.50, 10.60, 20.0
    n, e, d = 120.0, -80.0, 4.0

    # 0.x
    from more_transformations.more_casadi_transformations import LocalGeodesy
    ned = LocalGeodesy.displacement(lat0, lon0, h0, lat, lon, h)
    p1 = LocalGeodesy.displace(lat0, lon0, h0, n, e, d)
    bearing, rng = LocalGeodesy.ne_bearing_and_range(lat0, lon0, lat, lon)

    # 1.0
    from more_transformations.casadi import ecef
    ned = ecef.llh_to_ned(lat, lon, h, lat0, lon0, h0)
    p1 = ecef.ned_to_llh(n, e, d, lat0, lon0, h0)
    bearing_deg, rng = ecef.bearing_and_range(lat, lon, lat0, lon0)
    bearing = bearing_deg * 3.141592653589793 / 180.0

**Flat Earth: longitude and latitude swap places.**

.. code-block:: python

    lat0, lon0, h0 = 63.40, 10.40, 5.0
    lat, lon, h = 63.50, 10.60, 20.0
    n, e, d = 120.0, -80.0, 4.0

    # 0.x
    from more_transformations.more_casadi_transformations import ECEFFlatEarthTransforms
    ned = ECEFFlatEarthTransforms.llh_to_flat(lon, lat, h, lon0, lat0, h0)
    lon_a, lat_a, h_a = ECEFFlatEarthTransforms.flat_to_llh(n, e, d, lon0, lat0, h0)

    # 1.0
    from more_transformations.casadi import flat_earth
    ned = flat_earth.llh_to_ned(lat, lon, h, lat0, lon0, h0)
    lat_a, lon_a, h_a = flat_earth.ned_to_llh(n, e, d, lat0, lon0, h0)

**Geodesic functions: result order, degrees, sphere only.**

.. code-block:: python

    lat1, lon1 = 63.40, 10.40
    lat2, lon2 = 63.30, 10.00
    bearing_rad = 1.0

    # 0.x
    from more_transformations.more_casadi_transformations.geo_utils import distance_and_bearing, destination
    dist, bearing_r = distance_and_bearing(lat1, lon1, lat2, lon2)
    p = destination(lat1, lon1, bearing_rad, 1000.0)

    # 1.0
    from more_transformations.casadi import geodesic
    bearing_d, dist = geodesic.bearing_and_range(lat2, lon2, lat1, lon1, wrap="positive")
    bearing_r = bearing_d * 3.141592653589793 / 180.0
    p = geodesic.destination(lat1, lon1, bearing_rad * 180.0 / 3.141592653589793, 1000.0)

**UTM: the zone is given, the forward result is (northing, easting).**

.. code-block:: python

    lat, lon = 63.40, 10.40
    zone = 32

    # 0.x
    from more_transformations.more_casadi_transformations import UTM
    northing, easting = UTM.from_wgs84(lat, lon, zone=zone)
    back = UTM.to_wgs84(northing, easting, zone, True)

    # 1.0
    from more_transformations.casadi import utm
    northing, easting = utm.from_llh(lat, lon, zone=zone)
    back = utm.to_llh(northing, easting, zone, True)

**Bearing and range: the points swap places.**

.. code-block:: python

    p_from = ca.DM([1.0, 2.0, 0.5])
    p_to = ca.DM([4.0, 6.0, 1.5])

    # 0.x
    from more_transformations.more_casadi_transformations import MatrixTransforms
    bearing, rng = MatrixTransforms.bearing_and_range(p_from, p_to)

    # 1.0
    from more_transformations.casadi import angles
    bearing, rng = angles.bearing_and_range(p_to, p_from)

