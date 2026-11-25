"""The transformations of `more_transformations` in CasADi form.

``more_transformations.casadi.<module>`` has the same modules, function names,
argument names, order and defaults as the NumPy layer ``more_transformations.<module>``,
for use inside symbolic graphs. Inputs may be ``casadi.SX``, ``MX``, ``DM`` or
plain numbers; results are CasADi objects. The allowed differences are listed
in the documentation (``docs/casadi.rst``).

Without a graph form, and therefore left out: the value checks of ``linalg``
(``is_*``, ``assert_*``, ``ensure_*``), ``quaternion.mean``,
``attitude_determination.quest`` and ``pose_from_markers``,
``geodesic.decimal_to_dms`` and ``decimal_to_dm``, ``magnetic`` and ``geoid``.

``parameters`` holds the tools for the parameters of model blocks and
``utils`` the input helpers; neither is a transformation, and both are outside
the rule that mirrors the NumPy layer.

``casadi`` is a required dependency, but ``import more_transformations`` does
not load it; it is loaded when this subpackage is imported.

Examples
--------
>>> import casadi as ca
>>> from more_transformations.casadi import euler
>>> eta = ca.SX.sym("eta", 6)
>>> J = euler.J_body_to_eta(eta[3], eta[4], eta[5])
>>> J.shape
(6, 6)
"""

from more_transformations.casadi import (
    angles,
    attitude_determination,
    ecef,
    euler,
    flat_earth,
    frames,
    geodesic,
    linalg,
    parameters,
    pose,
    quaternion,
    rigid_body,
    rotations,
    utils,
    utm,
)

__all__ = [
    "angles",
    "attitude_determination",
    "ecef",
    "euler",
    "flat_earth",
    "frames",
    "geodesic",
    "linalg",
    "parameters",
    "pose",
    "quaternion",
    "rigid_body",
    "rotations",
    "utils",
    "utm",
]
