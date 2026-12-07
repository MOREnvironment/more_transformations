# Changelog

## 1.1.2 (2026-12-07)

One fix of the angle reduction in radians. No function changes its signature or
its input checks; returned values change by rounding-level amounts for angles
outside the range, also in functions that reduce an intermediate angle
(Changed values below), and at one edge of `wrap_0_2pi`.

### Fixed
- `angles.ssa` and `angles.wrap_0_2pi` in radians, their kernels
  (`kernels.ssa`, `kernels.wrap_0_2pi`) and their CasADi twins reduced by the
  binary64 `2 pi`, `fl(2 pi)`, which is `2.449e-16` short of `2 pi`. For an
  angle outside the range the result was off by that much per period: more
  than half an ulp for every result below 4 in magnitude, so for every `ssa`
  result (for example
  `ssa(3.529911371762259)` gave `-2.7532739354173272`, 0.55 ulp from the exact
  `-2.7532739354173277`), and by up to about `2e10` ulps for results near 0
  (`ssa(2 pi + 1e-10)`; `ssa(fl(2 pi))` gave 0, the exact value is
  `-2.449e-16`). The 1.1.1 notes said
  the reduction differs from the true one only beyond about `1e8`; that was
  wrong. They now reduce by the true `2 pi` in parts (Cody and Waite 1980):
  `fmod` by `fl(2 pi)` (exact), a whole period moved (exact), and the low part
  `2 pi - fl(2 pi)`, carried in three parts, subtracted with the rounding of
  the first subtraction kept, then one rounding. The result is the binary64
  value nearest the exact `x - 2 pi k`, checked against 200-bit values on
  365 260 inputs (in range, one and many periods out, up to `8.4e8`, near
  every `k pi` and `k 2 pi` with `k` up to `2^27`, and their binary64
  neighbours), for `|x|` below
  `2^27 fl(2 pi)` (`8.4e8` rad); beyond, the reduction by `fl(2 pi)` alone is
  kept, with the same bits as 1.1.1 (the sign of zero included). An angle
  already in range is returned unchanged, as before (the sign of zero
  included).
- `ssa`: the range holds the binary64 numbers above `-fl(pi)` up to `fl(pi)`
  (`ssa(-pi) = pi`, unchanged). An exact result that rounds to `-fl(pi)` now
  gives the point of the range nearest it on the circle: `fl(pi)` or
  `-3.1415926535897927`.
- `wrap_0_2pi`: `fl(2 pi)` is below `2 pi` and so in `[0, 2 pi)`;
  `wrap_0_2pi(fl(2 pi))` is now `fl(2 pi)` (it was 0, from the reduction by
  `fl(2 pi)`). An exact value nearer `2 pi` than `fl(2 pi)` still gives 0
  (`wrap_0_2pi(-1e-20)` is 0).
- The CasADi twins hold their error-free sums from CasADi's expression
  simplification (`fmod(x, 1e300)`, the identity), which would otherwise
  fold them to 0 in an SX or MX expression. The symbolic twins equal the
  kernels bit for bit except for the sign of a zero result: CasADi's
  simplifier drops `+ 0.0` and `0.0 - x`, so an SX or MX `ssa(-0.0)` is `+0.0`
  (as in 1.1.1's twins).
- The kernels rely on every operation being rounded as written (the
  error-free sums). They are not to be compiled with `fastmath=True`, which
  lets the compiler reassociate them away; the module documentation says so.

### Changed values
Functions that reduce an angle outside the range, also one they compute on
the way, now return the correctly rounded value where 1.1.1 returned one off
by about an ulp (far more near 0). The share of results that change, on
ordinary random inputs, is about:
- `frames.yaw_to_enu`, `frames.yaw_from_enu`, `frames.euler_to_enu_flu`: 25 %
  (`pi/2 - yaw` leaves the range for a quarter of the headings).
- `course_of(..., wrap="positive")`: 25 %.
- `ecef.bearing_and_range` with a positive bearing: 14 %.
- `geodesic.bearing_and_range`, `geodesic.destination`: 3 to 6 %.
- `roll_pitch_yaw_static`, `tilt_compensated_heading`: 1.5 to 6.5 %.
- `unwrap`: 3.6 % (steps of at least half a turn).
- `flat_earth.llh_to_ned` across the date line: by up to `1.5e-9` m.

An argument already in range gives the same bits as 1.1.1 in `ssa`,
`wrap_0_2pi`, `unwrap`, `unwrap_sequence`, signed `course_of`, `roll_of` and
the Euler and flow angles.
- `docs/kernels.rst` said a plain kernel call gives the bits of the compiled
  call. With the vector extensions of some CPUs (seen on AVX-512 machines,
  NumPy 2.2 and 2.5) NumPy computes `tan` and `arctan2` with its own vector
  code, up to 1 ulp from the math library Numba uses, so for `course_of`,
  `roll_of`, `roll_pitch_from_acc`, `transport_rate_ned` and the kernels
  calling them this held only elsewhere. The documentation now says so; CI
  checks bit for bit with every feature NumPy dispatches at run time switched
  off, and within `4 x 2^-52` relative with them (the first-order bound is `3
  x 2^-52`), at 65 points per kernel (it checked one).
- Tests: the reduction against 200-bit values, the in-range identity, the
  large-angle form, and the symbolic CasADi twins against the kernels. Two
  older test values and two doctests that held the reduction by `fl(2 pi)`
  are replaced by the exact values.

## 1.1.1 (2026-12-06)

Four forms that a compiled simulation loop still computed by hand, and one
fix of the package's angle range. No existing function changes its signature
or its input checks; one returned value changes, at one edge (Fixed below).

### Added
- `angles.unwrap_sequence(x, *, axis=-1, unit="rad")`, with a CasADi twin for a
  vector: the cumulative unwrap of a whole angle sequence, the array form of
  `angles.unwrap`. It has the structure of `numpy.unwrap` (corrections
  `ssa(dx) - dx` for steps of at least half a turn, summed and added to `x`),
  with the package wrap: a step of exactly `-pi` counts as `+pi`. It equals
  `numpy.unwrap` to rounding (the step is reduced exactly by `fmod`, not by
  `mod(dx + pi, 2 pi)`).
- `kernels.roll_pitch_from_acc(fx, fy, fz)`: roll and pitch of a body at rest
  from the specific force in BODY (FRD), NED, `phi = atan2(-fy, -fz)` wrapped
  into `(-pi, pi]`, `theta = atan2(fx, sqrt(fy^2 + fz^2))` (Fossen 2011,
  eqs. 11.268-11.269, p. 337), bit-equal to
  `attitude_determination.roll_pitch_from_acc`.
- `kernels.roll_of(y, z)`: the angle `ssa(atan2(z, y))` about the x axis of a
  direction in the plane normal to x, the inverse of `kernels.Rx_planar_entries`
  as `course_of` is the inverse of `course_tangent`; the zero vector gives 0.
- `kernels.meridian_radius(mu)`: the meridian radius of curvature (Farrell 2008,
  eq. 2.6, p. 32); `ecef.radii_of_curvature` now takes its second result from it,
  with the same bits.
- `kernels.transport_rate_ned(mu, h, v_n, v_e)`: the transport rate `w_en^n` in
  NED, `(v_e / (N + h), -v_n / (R_M + h), -v_e tan(mu) / (N + h))`, derived from
  the latitude and longitude rates.
- Tests: each new form against its inverse or its derivation, the kernels
  compiled against plain, and `meridian_radius` against
  `ecef.radii_of_curvature` bit for bit.

### Fixed

- `attitude_determination.roll_pitch_from_acc` (and so
  `attitude_determination.roll_pitch_yaw_static`), NumPy and CasADi, wrap the
  roll into the package range `(-pi, pi]`. Where `atan2(-fy, -fz)` gave `-pi`
  (a body upside down: `0 <= fy` below about `3.4e-16 fz`, `fz = +inf` with
  `fy >= 0`, or `fy = fz = +0.0`) they returned `-pi`, outside the range; they
  now return `pi`. Every other input gives the same bits (`ssa` returns an
  angle already in range unchanged); the pitch never changes.

## 1.1.0 (2026-12-05)

Compile-ready kernels for the rotation-vector and quaternion operations, so a
Numba-compiled loop can carry a unit quaternion and a rotation-vector error
without leaving `kernels`. No public function of 1.0.0 changes its signature,
its input checks or its returned values.

### Added
- `kernels.skew_entries`, `kernels.skew_into`: the skew matrix `S(v)`, the same
  bits as `rotations.skew`.
- `kernels.so3_exp_entries`, `kernels.so3_exp_into`, `kernels.so3_log`: the
  rotation-vector exponential (Rodrigues, with `(1 - cos t)/t^2` computed as
  `2 (sin(t/2)/t)^2` and a series below `t^2 = 1e-8`) and its logarithm
  through the unit quaternion; equal to `rotations.from_rotation_vector` and
  `rotations.to_rotation_vector` to rounding.
- `kernels.quaternion`: `q_normalize`, `q_conjugate`, `q_multiply`,
  `R_from_q_entries`, `R_from_q_into`, `q_body_to_ned`, `q_ned_to_body`,
  `q_from_R`, `q_from_rotation_vector`, `q_to_rotation_vector`; scalar first,
  `R(q)` BODY to NED, equal to `quaternion.normalize`, `conjugate`,
  `multiply`, `R_bn`, `body_to_ned`, `ned_to_body`, `from_R_bn`,
  `from_rotation_vector` and `to_rotation_vector` to rounding. A quaternion of
  norm below `1e-15` raises `ValueError`, compiled or not.
- Where the squared norm overflows (a rotation vector or a quaternion vector part above
  about `1e154`, or infinite), `so3_exp_entries`, `so3_exp_into`, `q_from_rotation_vector`
  and `q_to_rotation_vector` give `nan`, plain and compiled, as the NumPy functions do.
- Tests: every kernel against the NumPy function it mirrors (bit for bit or to
  rounding) on random and edge inputs, compiled against uncompiled (bit for
  bit where the platform's libm and NumPy give the same sin, cos and atan2,
  else to rounding), the package and the kernels without Numba, and the frame
  signs.

## 1.0.0 (2026-11-29)

The first stable API. It replaces the 0.x modules and classes; there is no
compatibility layer. The name table from 0.x is in `docs/migration.rst`.

### Input checks
Added after the first `v1.0.0` tag (2026-11-25) and before the release was published; the tag was moved to
include them. Each makes a call refuse an input it answered wrongly or with the wrong exception; no returned
value of an accepted input changes.

- `linalg.is_symmetric` raises `ValueError` for a non-square matrix, as documented. A 1 x n matrix used to
  return a value, because NumPy broadcast it against its n x 1 transpose. No value changes.
- `linalg.safe_inverse` raises `ValueError` for a negative `rcond` (a non-finite one was already refused); `rcond = 0` stays allowed (plain
  pseudo-inverse). No value changes.
- `attitude_determination.pitch_heading_from_baseline` raises `ValueError` for a `b_body` along the body y axis to
  rounding, not only when its x and z components are exactly 0: `hypot(bx, bz) <= 16 eps |b_body|`. Beyond it the
  pitch and heading were rounding noise. No value of an accepted input changes.
- `attitude_determination.quest` (and `pose_from_markers`, which calls it) raises `ValueError` for collinear or zero
  vectors, where it returned an arbitrary rotation: the gap between the two largest eigenvalues of the K-matrix
  (Shuster and Oh 1981), `2 (s2 + s3)`, is at most `16 eps` times the largest eigenvalue. No value of an accepted
  input changes.
- `ecef.ecef_to_llh` raises `ValueError`, not `OverflowError`, for a coordinate above 1e100 m in magnitude (the squares
  overflowed above about 1.3e154 m); NaN and infinite coordinates are refused by the same test. No value of an
  accepted input changes.
- `utm.from_llh` raises `ValueError` naming `lon` for a NaN or infinite longitude, with or without `zone`; it used to fail
  through `int(nan)` with an unrelated message, or, with a zone given, return NaN. A NaN or infinite latitude was
  already refused. No value of an accepted input changes.
- `geodesic.bearing_and_range` and `geodesic.destination` raise `ValueError`, naming the argument, for a NaN or
  infinite latitude, longitude, bearing or distance and for a latitude beyond 90 degrees (pi / 2 radians), in both
  models. The sphere used to return NaN for a NaN input and raise from inside `math.sin` for an infinite one; WGS-84
  returned NaN for a latitude above 90 degrees. No accepted value changes.
- `magnetic.decimal_year(None)` takes today's date in UTC, the WMM time scale, not the local date; the result differs
  by at most one day, 0.0027 yr. The field changes by at most 0.6 nT (0.16 nT at 80 N) and the declination by at
  most 0.03 degrees (0.0014 degrees at 80 N, 0.0007 degrees at 63 N) for that day, the largest values on a 5-degree
  grid up to 85 N. Any date in year 9999 raised `ValueError` by accident, from `date(10000, 1, 1)`; the length of the year
  now comes from the leap-year rule and every date is accepted. Dates given explicitly give the same values as before.
- `magnetic.declination` and `magnetic.field_ned` raise `ValueError`, naming the argument, for a NaN or infinite
  latitude, longitude or height and for a latitude beyond 90 degrees (pi / 2 radians); a refused element refuses the
  whole call. No accepted value changes.

### Documented
- `geodesic.decimal_to_dms`: the minutes come from `int()`, so a fraction of 59.99999999 minutes gives 59 minutes and
  59.9999 seconds, never 60 minutes and 0 seconds. No behaviour change.
- `utm.to_llh`: the domain of validity of Snyder's inverse series (round-trip error against the distance from the
  central meridian). Far outside the zone it returns meaningless latitudes without an error; that is unchanged.

### Tests
- `tests/test_magnetic.py` compares `magnetic.field_ned` with the WMM2025 test values of Table 6 of Chulliat et al.
  (2025), *The US/UK World Magnetic Model for 2025-2030: Technical Report* (doi:10.25923/prbc-s316), p. 27: X, Y, Z,
  I and D at 12 points. All agree to the rounding of the table (0.05 nT, 0.005 degrees). No code change.

### Added
- `pose` (class `Pose`), NumPy and CasADi: `compose`, `invert`, `transform_point`
  (also the sensor lever arm), `interpolate`, `exp` and `log` of a pose `(p, R)`;
  `to_matrix` and `from_matrix` between a pose and its 4 x 4 homogeneous matrix
  (`from_matrix` raises `ValueError` for a last row other than `[0, 0, 0, 1]` or a
  block that is not a rotation); `adjoint`, the 6 x 6 adjoint for twists `[v; omega]`,
  with the wrench form `adjoint(*invert(p, R)).T`.
- `linalg.transform_covariance(P, T)`: `T P T^T`, symmetrised.
- `quaternion.angle_between`, `error`, `to_double_gibbs` and `omega_matrix`.
- `euler.R_bn_jacobian`, `R_nb_jacobian`, `T_euler_jacobian` and `relative_velocity`.
- `angles.flow_angles`, `from_flow_angles`, `azimuth_elevation`,
  `from_azimuth_elevation`, `path_error` and `destination`.
- `ecef.geocentric_latitude`, `attitude_determination.tilt_compensated_heading` and
  `pitch_heading_from_baseline`, and the constant `constants.KNOT`.
- The keyword `wrap="signed" | "positive"` on `angles.course_of`, `angles.bearing_and_range`,
  `ecef.bearing_and_range` and `geodesic.bearing_and_range`. Every bearing function
  returns (-180, 180] degrees or (-pi, pi] radians by default, and `wrap="positive"` gives
  [0, 360) degrees or [0, 2 pi) radians.

### Changed
- `quaternion.to_euler` raises `ValueError` for `|q| < 1e-15`, as its docstring and
  the other quaternion functions do, where it returned angles or NaN.
- `GRAVITY_K` is the WGS-84 Somigliana constant 0.00193185265241 (NIMA TR8350.2,
  Table 3.4); it was 0.001931850400. `ecef.gravity` changes by at most 2.2e-8 m/s^2
  (largest at the poles, where it now equals the WGS-84 polar gravity 9.8321849378).
- Module functions are the implementation, with one namespace class per module:
  `angles`, `rotations`, `euler`, `quaternion`, `ecef`, `flat_earth`, `frames`,
  `rigid_body`, `attitude_determination`, `geodesic`, `utm`, `magnetic`,
  `linalg`. A namespace class holds exactly the names in its module's `__all__`.
- One name per operation; latitude before longitude and a point before its
  reference everywhere; `unit` keyword-only and, in the geodetic modules, applied
  to every angle including bearings and the declination; options keyword-only.
- The CasADi layer is `more_transformations.casadi`, with the same module and
  function names and signatures as the numpy layer except the differences listed
  in `docs/casadi.rst`. The parameter tools are `more_transformations.casadi.parameters`.
- Every `tol` option (`linalg.is_symmetric`, `ensure_symmetric`, `is_positive_definite`,
  `rotations.vex`, `normalize`, `ecef.ecef_to_llh`, `ned_to_llh`, `enu_to_llh`, CasADi
  `rotations.vex` and `normalize`, and `symmetry_tolerance` of `casadi.parameters.check_symmetric_positive_definite`)
  must be finite and >= 0, else `ValueError` naming `tol`. `linalg.ensure_symmetric`
  returns a matrix whose asymmetry is at most `tol` unchanged, so an exactly symmetric
  matrix passes at `tol=0` without a warning.
- `geoid.undulation` reduces a radian longitude modulo 2 pi before converting to degrees,
  so the largest floats give a finite value.
- `J_body_to_eta` returns J only; `linalg.is_positive_definite` returns `bool`
  for one matrix.
- Every public NumPy function takes one input or a batch, with the components on
  the last axis: a vector is (3,) or (N, 3), a quaternion (4,) or (N, 4), a
  6-vector (6,) or (N, 6), a matrix (3, 3) or (N, 3, 3); scalar arguments are ()
  or (N,) and broadcast. A single input gives the single-shaped result, bit for
  bit as before; a function that returns several scalars returns a tuple of (N,)
  arrays. `ecef.llh_to_ecef` and `flat_earth.llh_to_ned` return (N, 3) for a
  batch, no longer (3, N). `quaternion.mean`, `angles.circular_mean`,
  `attitude_determination.quest` and `pose_from_markers` solve one problem from
  many samples and `magnetic.decimal_year` takes one date, so each takes one
  problem per call. Every data argument broadcasts to the common batch shape
  and every element of a returned tuple has that shape, also when it does not
  depend on the varying argument; `attitude_determination.roll_pitch_yaw_static`
  takes one magnetometer reading for a batch of specific forces, or the reverse.
- A keyword option that is one number, flag or name (`gamma`, `step`, `every`,
  `tol`, `rcond`, `iterations`, `declination`, `radius`, `inplace`, `warn`, the
  `Parameter` flags, `symmetry_tolerance`, an output name) is checked before any
  computation: a positive integer, a finite number, a `bool` or a `str`, with
  `ValueError` or `TypeError` otherwise. `geodesic.decimal_to_dms` and
  `decimal_to_dm` raise `ValueError` for infinity and NaN.
- `euler.T_euler_jacobian` differentiates the expression `T_euler` evaluates:
  inside the `|cos(theta)| <= 1e-12` band its `theta` column is the derivative
  with the constant denominator.
- `angles.flow_angles` returns an angle of attack of 0 for a zero velocity, of
  either sign of zero.
- `quaternion.to_euler` is annotated as scalar or array per element, and the
  integration steps accept an array `dt`.
- The SO(3) tools are in `rotations`: `euler.so3_exp` is
  `rotations.from_rotation_vector`, `euler.so3_log` is
  `rotations.to_rotation_vector`, `euler.angle_axis` is `rotations.angle_axis`
  and `euler.normalize_R` is `rotations.normalize`, in NumPy and CasADi, with
  batch forms.
- `numpy`, `casadi` and `numba` are required dependencies. `import more_transformations`
  loads neither `casadi` nor `numba`; Numba is registered through its
  `numba_extensions` entry point.
- The distribution is named `more-transformations`.
- The kernel modules are named after the module they serve: `kernels.rotations`,
  `kernels.angles`, `kernels.euler`, `kernels.ecef`. The public import stays
  `from more_transformations.kernels import <name>`.
- `R_NED_ENU` and `R_FRD_FLU` are read-only.
- `magnetic.decimal_year` raises `TypeError` for an unsupported type;
  `linalg.safe_inverse` raises `ValueError` for input that is not a square matrix or a stack of them.
- `angles.bearing_and_range(p, p0)` takes the point first and the reference
  second, numpy and CasADi.
- `casadi.parameters.symbols(..., *, kind)` and
  `check_symmetric_positive_definite(..., *, symmetry_tolerance)` take their option
  by keyword; the module declares `__all__`.
- `HEIGHT_MIN` is in `constants`; `ecef` no longer exports it.
- `geodesic` with `model="wgs84"` and `magnetic.declination` are computed in the
  library, with no `pyproj` and no `pygeomag`.
- The bearing and the range between coincident points are 0, for both models and
  both backends; coincident means the same latitude and the same longitude modulo
  360 degrees, or both at the same pole whatever the longitude.
- `quaternion.slerp` is exactly `q1 (q1* x q2)^t` for every real `t`, with no
  fallback to linear interpolation, so extrapolation near the identity is exact.
- Every public function raises `ValueError` or `TypeError` for an invalid shape,
  value or type, numpy and CasADi, symbolic arguments included; a sphere radius
  that is not positive raises `ValueError`.
- `Parameter(...)`: `minimum_exclusive`, `maximum_exclusive` and `source_kind` are
  keyword-only; `kernels.euler.GIMBAL_TOL` is private.

### Removed
- Every 0.x module, class and function, the deprecation helpers, and the
  `more_transformations.more_casadi_transformations` package.
- The `casadi`, `numba`, `all`, `geodesy` and `magnetic` extras.
- `kernels.T_euler_batch` and `kernels.T_euler_inv_batch`; use `euler.T_euler`
  and `euler.T_euler_inv` with arrays.

### Added
- `magnetic.field_ned(lat, lon, h=0.0, *, date=None, high_resolution=False, unit="deg")`
  returns the main field in NED [nT] with the declination and the inclination,
  from the WMM2025 report equations; `declination` is its second result.
- `geoid.undulation(lat, lon, *, unit="deg")` (class `Geoid`): the EGM96 geoid undulation `N` in metres,
  bilinear on the 15-arc-minute grid of the package data (loaded on first use, about 0.7 MB), for
  `h = H + N` between a height above mean sea level and one above the WGS-84 ellipsoid. NumPy only, no CasADi form.
- Documentation in `docs/` (Sphinx), `CITATION.cff`, `CONTRIBUTING.md`.
- CI builds the wheel and runs the tests against the installed package and
  compiles every kernel with Numba.

## 0.6.0 (2026-11-21)

### Added
- `FrameConventions`: batched `(N, 3)` NED↔ENU and FRD↔FLU swaps; quaternion
  order helpers between `(w, x, y, z)` and ROS `(x, y, z, w)`; `to_frame` /
  `from_frame` with a frame parameter `"NED"` or `"ENU"` (any case) for world
  and body vectors, rotations and quaternions.
- `LocalGeodesy.llh_to_enu` / `enu_to_llh` and
  `ECEFFlatEarthTransforms.llh_to_flat_enu` / `flat_enu_to_llh`.
- `kernels.course_of`, `kernels.bearing_range`;
  `MatrixTransforms.course_of` / `bearing_and_range` (frame `"NED"` or
  `"ENU"`). A zero vector has course 0.
- `MatrixTransforms.circular_mean` (weighted; scale-free in the weights; 0 for
  a zero resultant).
- numpy `MatrixTransforms.Rzyx_row3`.

## 0.5.1 (2026-11-21)

### Fixed
- Euler angles from a rotation or quaternion at and near pitch ±90°: pitch from
  `atan2(-R31, sqrt(R32² + R33²))`, gimbal case `φ = 0`, `ψ = atan2(-R12, R22)`.
  One implementation for `euler_from_R_bn` and `quaternion_to_euler(_fossen)`.
- Longitude difference across ±180° in `llh_to_flat` and in UTM forward and inverse.
- `ecef_to_llh` at the Earth centre returns `(0, 0, -a)`. The numpy version
  raises `ValueError` below its height domain (-1e5 m) or without convergence;
  the domain is -1e5 m to 1e9 m, and results above it are returned without the
  guarantee.
- Angle wraps reduce the original angle before the period correction, so large
  angles keep their remainder.
- CasADi `dms_to_decimal` treats `-0.0` degrees as negative; CasADi `floor_mod`
  takes the sign of the modulus.
- `convert_vec` and `convert_vec_quat` (numpy and CasADi) read `"body"`/`"ned"` in
  any case; before, any other spelling than lowercase rotated the wrong way. Other
  names raise `ValueError`. numpy `T_euler` and `T_euler_inv` raise for an unknown
  `mode`.

### Changed
- WGS-84 `b`, `e²`, `e'²` derived from the defining `a` and `1/f`; normal gravity
  and the meridian radius use `WGS84_E2`.
- CasADi `ecef_to_llh` default `iterations` is 4.
- Packaging: `pyproject.toml` (setuptools, setuptools-scm); the version comes from
  the git tag; `py.typed`; extra `numba`. `setup.py` removed.

### Added
- `kernels.ssa_deg`, `wrap_0_2pi`, `wrap_0_360`, `euler_from_R_entries`,
  `prime_vertical_radius`; CasADi `wrap_pm_180`, `wrap_0_2pi`, `wrap_0_360`.

### Known limits
- The normal-gravity constants `GRAVITY_EQUATOR` and `GRAVITY_K` were not yet
  checked against the WGS-84 definition (NIMA TR8350.2).

## 0.5.0
- Angles wrap to `(-π, π]` everywhere (π included, -π maps to π).
- `more_transformations.kernels`: compile-ready plain functions; the class
  methods are built from them.
- `mode` accepts only `"fossen"`; other values raise `ValueError`.

## 0.4.6
- `UTM.from_wgs84(..., zone=...)` forces the zone.

## 0.4.5
- `magnetic_declination(..., high_resolution=True)`: WMMHR-2025; `pygeomag>=1.1`.

## 0.4.4
- `QuatNEDBodyTransforms.from_rotation_vector`, `to_rotation_vector`,
  `from_double_gibbs_vector`.

## 0.4.3
- `ECEFNEDtransform.earth_rate_ned`.

## 0.4.2
- `MatrixTransforms.unwrap_angle`.

## 0.4.1
- Batched rotations: `R_bn_batch`, `Rx_batch`, `Ry_batch`, `Rz_batch`, `Rzyx_batch`.

## 0.4.0
- `rigid_body_transforms`, `frame_conventions`; quaternion `slerp`,
  `mean_quaternion`, `q_between_vectors`.

## 0.3.0
- `local_geodesy`, `utm`, `magnetic`, DMS conversions in `geo_utils`.
- Fixed: `ecef_to_ned_matrix` returned the transpose (NED → ECEF).

## 0.2.0
- `MatrixTransforms.vex`, `so3_log`, `angle_axis`, `q_from_R`, `attitude_determination`.
- Fixed: `MatrixTransforms.Rzyx` computed `Rx(ψ)Ry(θ)Rz(φ)`.
- `MatrixTransforms.Rx/Ry/Rz` take radians.
