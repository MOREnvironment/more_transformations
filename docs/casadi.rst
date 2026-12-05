NumPy and CasADi
================

``more_transformations.casadi.<module>`` has the same modules, function names,
argument names, argument order, defaults and namespace classes as the NumPy
layer, for these modules: ``angles``, ``rotations``, ``pose``, ``euler``,
``quaternion``, ``ecef``, ``flat_earth``, ``frames``, ``rigid_body``,
``attitude_determination``, ``geodesic``, ``utm`` and ``linalg``. Inputs may
be ``SX``, ``MX``, ``DM``, numbers or (nested) sequences; results are CasADi
objects. A test compares the ``inspect.signature`` of every function with its
NumPy twin.

Allowed differences
-------------------

Signatures:

- ``ecef.ecef_to_llh(..., iterations=4)`` takes a fixed number of latitude
  iterations instead of the tolerance ``tol``.
- ``angles.circular_mean`` has no ``axis`` argument.
- ``angles.unwrap_sequence`` takes a vector only: its ``axis`` must be ``-1`` or ``0``.
- ``linalg.symmetrize`` has no ``inplace`` argument.
- ``linalg.safe_inverse`` has no ``rcond`` argument.

Behaviour:

- No batch forms: one point, one attitude or one measurement at a time (map
  the function instead). ``Rx``, ``Ry``, ``Rz``, ``R_bn``, ``T_euler`` and the
  other matrix functions take scalars. The ``(N, 3)`` matrix input of the
  ``frames`` swaps is the one exception.
- A graph cannot raise on a value, so the value checks are not performed:
  zero-norm quaternions and vectors, skew-symmetry in ``rotations.vex``,
  negative weights in ``angles.circular_mean``, the height domain of
  ``ecef.ecef_to_llh``.
- ``pose.from_matrix`` checks the last row ``[0, 0, 0, 1]`` and the rotation block
  only for a numeric ``T`` (``DM`` or numbers); a symbolic ``T`` is split into its blocks.
- ``rotations.normalize`` does one Newton-Schulz step and has no SVD projection;
  ``step``, ``every`` and ``tol`` are accepted and not used.
  ``euler.integrate_R_bn`` does not use ``step``.
- ``rotations.angle_axis`` returns the angle 0 (not the norm) below the threshold
  ``1e-12``, so that its derivative stays finite at the identity.
- ``quaternion.slerp`` and ``pose.interpolate`` take a scalar ``t``.
- ``angles.path_error`` and ``attitude_determination.pitch_heading_from_baseline``
  raise ``ValueError`` for ``p0 = p1`` and for a baseline along the body y axis only when the
  arguments are numbers (``DM``), not in a graph.
- ``linalg.safe_inverse`` is ``casadi.inv``: there is no pseudo-inverse fallback
  for a singular matrix.
- ``geodesic`` supports ``model="sphere"`` only; ``model="wgs84"`` raises
  ``ValueError``.
- ``utm.from_llh`` needs ``zone``, because a graph cannot pick it from a
  symbolic longitude, and returns ``(northing, easting)`` only. ``utm.to_llh``
  and ``utm.distance`` take ``zone`` and ``north`` as Python values.
- ``ecef.ned_to_llh`` and ``ecef.enu_to_llh`` take ``iterations=10`` instead
  of ``tol``, as ``ecef_to_llh`` does.
- ``frames.R_NED_ENU`` and ``frames.R_FRD_FLU`` are ``casadi.DM`` constants; do
  not modify them.

Left out because they have no graph form: the value checks of ``linalg``
(``is_symmetric``, ``ensure_symmetric``, ``is_positive_definite``,
``assert_positive_definite``), ``quaternion.mean``,
``attitude_determination.quest`` and ``pose_from_markers``,
``geodesic.decimal_to_dms`` and ``decimal_to_dm``, and ``magnetic`` (``declination``,
``field_ned`` and ``decimal_year``: the field model reads coefficient files) and
``geoid`` (``undulation``: the geoid model is a table read from a data file).

Parameter tools
---------------

``more_transformations.casadi.parameters`` holds the tools for model-block
parameters (``Parameter``, ``unset``, ``is_unset``, ``symbols``,
``check_values``, ``freeze``, ``compose`` and
``check_symmetric_positive_definite``). They are not transformations and are
outside the rule that mirrors the NumPy layer.

``more_transformations.casadi.utils`` holds the input helpers ``as_vector``,
``as_matrix`` and ``floor_mod``, also outside that rule.

CasADi is imported only by this subpackage.
