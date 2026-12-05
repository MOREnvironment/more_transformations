# [more_transformations](https://morenvironment.github.io/more_transformations/)

**Coordinate frame, attitude and geodetic transformations for marine robotics, in Python.**

Python ≥ 3.10 · NumPy 1.26 and 2.x · CasADi · Numba · Apache-2.0

`more_transformations` is one library for the conversions a marine robot needs between its body, the local navigation
frame, the Earth and the robotics world frames. It covers rotation matrices, ZYX Euler angles, unit quaternions and
poses, NED/ENU and FRD/FLU frames, exact WGS-84 geodesy, UTM, geodesics on the ellipsoid, the World Magnetic Model and
the EGM96 geoid. The methods follow Fossen (2011), *Handbook of Marine Craft Hydrodynamics and Motion Control*. The
docstring of every function cites the source, equation and page it implements.

The C++ counterpart, [more_transformations_cpp](https://github.com/MOREnvironment/more_transformations_cpp), has the
same modules, names, argument order and defaults.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Conventions](#conventions)
- [Modules](#modules)
- [CasADi Form](#casadi-form)
- [Compile-Ready Kernels](#compile-ready-kernels)
- [Block Parameters](#block-parameters)
- [Coming from 0.x](#coming-from-0x)
- [Tests and Documentation](#tests-and-documentation)
- [References](#references)
- [License](#license)
- [Credits](#credits)

## Features

- **Single values and batches.** Every NumPy function takes a single input or a batch, with the components on the
  last axis.
- **Symbolic form.** The same modules exist in CasADi form, for symbolic models, optimisation and MPC.
- **Compile-ready kernels.** Plain functions that Numba compiles. For rotations, Euler-rate maps, angle wraps and the
  Earth quantities they are the single implementation behind the NumPy layer, bit for bit; the quaternion and
  rotation-vector kernels equal their NumPy functions to rounding.
- **Exact geodesy.** WGS-84 ECEF, local NED/ENU, UTM, and geodesics after Karney (2013). The World Magnetic Model is
  implemented in the package itself, with no further dependency.
- **Marine and robotics frames.** NED/FRD ↔ ENU/FLU (REP-103) and any right-handed axis triad, for vectors,
  rotations, quaternions, Euler angles, yaw and covariances.
- **Light import.** `import more_transformations` loads neither CasADi nor Numba.

## Requirements

| Package | Version | Notes |
| :--- | :---: | :--- |
| Python | ≥ 3.10 | |
| `numpy` | ≥ 1.26 | 1.26 and 2.x |
| `casadi` | ≥ 3.5.5 | loaded only by `more_transformations.casadi` |
| `numba` | ≥ 0.59 | never imported by the package itself |

## Installation

```bash
pip install more-transformations
```

To install from a release tag:

```bash
pip install "more-transformations @ git+https://github.com/MOREnvironment/more_transformations.git@v1.1.0"
```

The same line goes into a `pyproject.toml` dependency list. Pin a release, not a branch or a commit. The version comes
from the git tag: a tag `v1.0.0` installs as `1.0.0`. `more_transformations.__version__` gives the installed version.

For development, in a clone:

```bash
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from more_transformations import angles, ecef, euler, frames, geodesic, geoid, magnetic, pose, quaternion, utm
```

### Attitude

```python
phi, theta, psi = 0.1, -0.05, 1.2                                 # ZYX Euler angles [rad]

R = euler.R_bn(phi, theta, psi)                                   # BODY -> NED
v_ned = euler.body_to_ned([2.0, 0.1, 0.0], phi, theta, psi)       # body velocity in NED

q = quaternion.from_euler(phi, theta, psi)                        # (w, x, y, z)
phi2, theta2, psi2 = quaternion.to_euler(q)
```

### Angles

```python
e_psi = angles.ssa(psi - 3.0)                                     # smallest signed angle, (-pi, pi]
heading = angles.wrap_0_2pi(-90.0, unit="deg")                    # 270.0
```

### Geodesy

The geodetic functions take degrees by default, and a point comes before its reference.

```python
lat0, lon0, h0 = 63.4305, 10.3951, 0.0                            # reference point

# Geodetic <-> local NED (exact WGS-84 through ECEF)
n, e, d = ecef.llh_to_ned(63.4400, 10.4100, -5.0, lat0, lon0, h0)
lat, lon, h = ecef.ned_to_llh(n, e, d, lat0, lon0, h0)

# UTM
northing, easting, zone, north = utm.from_llh(lat0, lon0)         # zone 32, north

# Geodesics on the WGS-84 ellipsoid (Karney 2013); the default model is the sphere
bearing, distance = geodesic.bearing_and_range(63.4400, 10.4100, lat0, lon0, model="wgs84")
lat1, lon1 = geodesic.destination(lat0, lon0, 45.0, 1000.0, model="wgs84")
```

### Magnetic field and geoid

```python
# Declination [deg], east positive: true heading = magnetic heading + declination
decl = magnetic.declination(lat0, lon0, 0.0, date=2026.5)

# Field vector in NED [nT], declination and inclination
B, D, I = magnetic.field_ned(lat0, lon0, 0.0, date=2026.5)

# EGM96 geoid undulation [m], for h = H + N
N = geoid.undulation(lat0, lon0)
```

### Batches

```python
v_batch = euler.body_to_ned(np.ones((100, 3)), phi, theta, psi)   # one row per sample, (100, 3)
```

Data arguments broadcast against each other, so a reference point can stay a single value.

### Robotics frames

The library works in NED/FRD, the marine convention. Much robotics software uses ENU and a forward-left-up body (FLU),
as in ROS (REP-103), and many message formats store quaternions as (x, y, z, w). Other axis conventions, such as the
Y-up frames of 3-D scenes, are reached through any right-handed axis triad.

```python
v_enu = frames.ned_to_enu([1.0, 2.0, 3.0])
R_enu = frames.to_frame(R, kind="rotation", frame="ENU", body="FLU")
P_enu = frames.covariance_to_frame(P, kind="world", frame="ENU")  # a position covariance
psi_enu = frames.yaw_to_enu(psi)

q_xyzw = quaternion.to_xyzw(frames.q_to_enu_flu(q))               # ENU/FLU, (x, y, z, w) order
```

[`docs/conventions.rst`](docs/conventions.rst) has worked examples: glTF Y-up scenes, the planar 3-DOF rotation, yaw
from a message quaternion, and angular velocity from two attitudes.

### Poses

```python
p2, R2 = pose.compose([1.0, 0.0, 0.0], R, [0.0, 2.0, 0.0], np.eye(3))
```

### Namespace classes and errors

Each module also has a namespace class with the same functions:

```python
from more_transformations.euler import Euler

R = Euler.R_bn(phi, theta, psi)
```

Invalid input raises `ValueError` or `TypeError`, with a message that names the argument:

```python
utm.from_llh(85.0, 10.0)
# ValueError: Latitude 85.0 outside UTM domain [-80, 84] deg
```

## Conventions

- **Units.** Angles are in radians, except in the geodetic modules (`ecef`, `flat_earth`, `geodesic`, `utm`,
  `magnetic`, `geoid`). There `unit="deg"` (the default) or `"rad"` applies to every angle a function takes or returns,
  bearings included.
- **Wrap.** Angles wrap to (−π, π]: π is included, −π is not. Bearings are signed by default; `wrap="positive"` gives
  [0, 2π).
- **Argument order.** Latitude comes before longitude, and a point before its reference:
  `f(lat, lon, h, lat0, lon0, h0)`.
- **Frames.** The world frame is NED (z down), and the body frame is forward-starboard-down. `R_bn` maps BODY → NED.
- **Quaternions.** Quaternions are scalar-first (w, x, y, z). `quaternion.to_xyzw` gives the (x, y, z, w) order.
- **Batches.** The components are on the last axis: (N, 3) vectors, (N, 4) quaternions, (N, 3, 3) rotations.
- **Options.** Arguments with a default that are not data are keyword-only.

## Modules

| Module | Contents |
| :--- | :--- |
| `angles` | `ssa` (−π, π], `wrap_0_2pi` [0, 2π), `unwrap`, `unwrap_sequence`, `circular_mean`, `course_of`, flow angles, azimuth and elevation, along-/cross-track `path_error`, planar `destination`, `bearing_and_range` in a local plane |
| `rotations` | `Rx`, `Ry`, `Rz`, `skew`, `vex`, `H_matrix`, SO(3) exp/log (`from_rotation_vector`, `to_rotation_vector`), `angle_axis`, `normalize` |
| `euler` | ZYX Euler angles: `R_bn`, `R_nb`, `from_R_bn`, `body_to_ned`, `T_euler`, `J_body_to_eta`, kinematics, rotation-matrix integration, Jacobians, relative velocity |
| `quaternion` | unit quaternions (w, x, y, z): algebra, rotation matrices, Euler conversion, kinematics, integration, slerp, mean, attitude error, angle between, Gibbs vectors, (x, y, z, w) message order |
| `pose` | rigid-body poses (p, R): `compose`, `invert`, `transform_point`, `interpolate`, SE(3) `exp`/`log`, 4×4 matrices, `adjoint` |
| `ecef` | exact WGS-84: geodetic ↔ ECEF ↔ local NED/ENU, bearing and range, geocentric latitude, normal gravity, Earth rate, radii of curvature |
| `flat_earth` | the flat-Earth approximation, with the same function names and signatures as `ecef` |
| `frames` | NED/FRD ↔ ENU/FLU and any right-handed axis triad, for vectors, rotations, quaternions, Euler angles, yaw and covariances |
| `geodesic` | bearing, range and destination on a sphere or the WGS-84 ellipsoid (Karney 2013); DMS ↔ decimal degrees |
| `utm` | UTM ↔ geodetic (Snyder series), optional forced zone, distance |
| `rigid_body` | lever-arm transfer of velocity, acceleration, twist and wrench |
| `attitude_determination` | QUEST, pose from markers, static roll/pitch/yaw, tilt-compensated heading, two-antenna pitch and heading |
| `magnetic` | World Magnetic Model 2025 (and the high-resolution WMMHR): field vector, declination |
| `geoid` | EGM96 geoid undulation `N` (15′ grid, bilinear), for `h = H + N` between mean-sea-level and ellipsoidal height |
| `linalg` | symmetry and positive-definiteness checks, `symmetrize`, `safe_inverse`, covariance transform |
| `constants` | WGS-84 (derived from the defining `a` and `1/f`), normal-gravity coefficients, UTM constants, `KNOT` |
| `kernels` | compile-ready plain functions (see below) |
| `casadi` | the same modules in CasADi form (see below) |

The full list, with every signature, is in the
[API reference](https://morenvironment.github.io/more_transformations/api.html).

## CasADi Form

`more_transformations.casadi` has the same modules, function names, argument names, order and defaults as the NumPy
modules, for symbolic graphs (`ca.SX`, `ca.MX`). Inputs may be CasADi types, numbers, nested lists or NumPy arrays,
and the results are CasADi objects. The NumPy package never imports `casadi`.

```python
import casadi as ca
from more_transformations.casadi import euler

eta = ca.SX.sym("eta", 6)
J = euler.J_body_to_eta(eta[3], eta[4], eta[5])
```

A branch that depends on a value becomes a `ca.if_else` that chooses the same branch as NumPy. The branch not taken
gets safe denominators, so derivatives stay finite.

The differences from the NumPy layer are listed in [`docs/casadi.rst`](docs/casadi.rst). The signatures differ in four
places:
- `ecef_to_llh(..., iterations=4)` instead of `tol`;
- no `axis` in `angles.circular_mean`;
- no `inplace` in `linalg.symmetrize`;
- no `rcond` in `linalg.safe_inverse`.

These have no symbolic form and are not available as CasADi:
- the value checks of `linalg`;
- `quaternion.mean`;
- `attitude_determination.quest` and `pose_from_markers`;
- the `model="wgs84"` path and the DMS formatting of `geodesic`;
- `magnetic` and `geoid`.

## Compile-Ready Kernels

`more_transformations.kernels` holds module-level functions of floats that return a float or a fixed-size tuple. They
are written only in the arithmetic that `numba.njit` accepts. They cover rotations, Euler-rate maps, angle wraps,
planar course rotation and the angle of a direction about the x axis, Euler angles from a rotation, roll and pitch
from the specific force, Earth rate, transport rate and the prime-vertical and meridian radii, the skew matrix, the
rotation-vector exponential and logarithm, and the unit-quaternion product, conjugate, normalisation, rotation matrix,
vector rotation and extraction from a matrix; the full list is `kernels.__all__`. A matrix is passed as its nine
row-major entries and a quaternion as its four components, scalar first. For the rotations, Euler-rate maps, angle
wraps, Earth rate and the radii of curvature they are the single implementation: the NumPy functions build their
results from them, bit for bit. The skew kernels give the same bits as `rotations.skew`, which keeps its own code.
The quaternion and rotation-vector kernels take scalars only; the NumPy functions of `quaternion` and `rotations`
keep their vectorised form, and the tests hold each pair to rounding.

Compile them with `numba.njit(kernels.body_to_ned)`, or call them from your own compiled code. The kernels are
registered with `numba.extending.register_jitable` through Numba's extension entry point, so importing the package
never imports Numba.

## Block Parameters

`more_transformations.casadi.parameters` has helpers for a model block written as one CasADi function, whose inputs
are the state plus one named input per declared parameter. They are not transformations, and the rule that mirrors the
NumPy layer does not apply to them.

```python
from more_transformations.casadi.parameters import (
    Parameter, symbols, check_values, freeze, compose, check_symmetric_positive_definite)

DECLARED = (
    Parameter("hull_mass", (1, 1), "kg", "hull mass", 0.0, minimum_exclusive=True),
    Parameter("hull_center_of_gravity", (3, 1), "m", "CO -> CG, body FRD"),
)
p = symbols(DECLARED)                     # {"hull_mass": SX 1x1, ...}
values = check_values(DECLARED, numbers)  # numbers -> ca.DM; ValueError names the parameter
frozen = freeze(block, DECLARED, numbers) # block with the numbers inside
merged = compose(("rigid_body", rb), ("hydrostatics", hs))
check_symmetric_positive_definite(frozen(nu=..., nu_r=...), "M")
```

## Coming from 0.x

1.0 has no compatibility layer: the 0.x classes and names are gone. Every old name and its 1.0 replacement is listed
in [`docs/migration.rst`](docs/migration.rst).

## Tests and Documentation

```bash
pip install -e ".[dev]"
python -m pytest
```

The documentation is at
[morenvironment.github.io/more_transformations](https://morenvironment.github.io/more_transformations/). To build it
locally:

```bash
pip install -e ".[docs]"
sphinx-build -W docs docs/_build/html
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## References

- Fossen, T. I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*. Wiley.
- Fossen, T. I. (2021). *Handbook of Marine Craft Hydrodynamics and Motion Control* (2nd ed.). Wiley.
- Farrell, J. A. (2008). *Aided Navigation: GPS with High Rate Sensors*. McGraw-Hill.
- Groves, P. D. (2013). *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems* (2nd ed.). Artech House.
- Solà, J. (2017). Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508.
- Solà, J., Deray, J. and Atchuthan, D. (2018). A micro Lie theory for state estimation in robotics. arXiv:1812.01537.
- Karney, C. F. F. (2013). Algorithms for geodesics. *Journal of Geodesy*, 87, 43–55.
- Snyder, J. P. (1987). *Map Projections: A Working Manual*. U.S. Geological Survey Professional Paper 1395.
- Chulliat, A. et al. (2025). *The US/UK World Magnetic Model for 2025–2030: Technical Report*. NOAA NCEI. doi:10.25923/prbc-s316.
- Shuster, M. D. and Oh, S. D. (1981). Three-axis attitude determination from vector observations. *Journal of Guidance and Control*, 4(1), 70–77.
- Shoemake, K. (1985). Animating rotation with quaternion curves. *SIGGRAPH Computer Graphics*, 19(3), 245–254.
- Breivik, M. and Fossen, T. I. (2005). Principles of guidance-based path following in 2D and 3D. *Proc. 44th IEEE CDC-ECC*.
- Fossen, T. I. and Perez, T. (2004). Marine Systems Simulator (MSS). [github.com/cybergalactic/mss](https://github.com/cybergalactic/mss)
- Foote, T. and Purvis, M. (2010). REP-103, *Standard Units of Measure and Coordinate Conventions*. [ros.org/reps/rep-0103](https://www.ros.org/reps/rep-0103.html)

## License

Apache License 2.0. See [LICENSE](LICENSE).

## Credits

| Academic Title | Author | GitHub | E-mail | Organization |
| :--- | :---: | :---: | :---: | :---: |
| PhD Candidate | Enio Krizman | [@kr1zzo](https://github.com/kr1zzo) | enio.krizman@ntnu.no / krizman.enio@outlook.com | NTNU |

#### [&copy; Centre of Excellence in Maritime Robotics and Technologies for Sustainable Blue Economy, 2026.](https://marble.eu/)
<img src="https://raw.githubusercontent.com/MOREnvironment/more_transformations/main/assets/marble.png" alt="MARBLE" width="250"/>

#### [&copy; Norwegian University of Science and Technology, Department of Marine Technology, 2026.](https://www.ntnu.no/imt)
<img src="https://raw.githubusercontent.com/MOREnvironment/more_transformations/main/assets/ntnu.png" alt="NTNU" width="240"/>
