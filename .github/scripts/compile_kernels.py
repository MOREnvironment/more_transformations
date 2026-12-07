"""Compile every kernel with numba.njit and compare it with the plain call.

Run against an installed package:

    python compile_kernels.py            # bit for bit
    python compile_kernels.py --eps 4    # within 4 x 2^-52, relative

Each kernel is called at 0.3 for every scalar argument and at 64 random points with every scalar argument in
[-1.4, 1.4]. Bit for bit holds when NumPy and Numba compute the elementary functions with the same math library; on a
CPU with vector extensions (seen on AVX-512 runners, NumPy 2.2 and 2.5) NumPy computes tan and arctan2 with its own
vector code, 1 ulp apart at most (docs/kernels.rst). A
kernel's output is then at most 3 x 2^-52 apart, relative, to first order: an arctan2 kernel returns the arctan2 value
(1 ulp, at most 2^-52 relative), transport_rate_ned rounds tan's value twice more (v_e tan / (N + h): 2^-52 from tan
and 2^-53 for each of the two roundings on each side). CI runs the bit-for-bit check with every feature NumPy dispatches at run
time switched off (NPY_DISABLE_CPU_FEATURES) and the check within 4 x 2^-52 (3 plus the second-order terms) without.
"""

import argparse
import inspect
import sys

import numpy as np
from numba import njit

import more_transformations.kernels as kernels


# a rotation matrix argument ``m`` is passed as its nine row-major entries
ROTATION = tuple(float(x) for x in np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]).ravel())
DRAWS = 64


def example_args(fn, values):
    args = []
    for name in inspect.signature(fn).parameters:
        args.append(np.zeros((3, 3)) if name == "out" else ROTATION if name == "m" else next(values))
    return args


def agree(a, b, eps):
    if a is None or b is None:
        return a is b
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    if eps == 0:
        return np.array_equal(a, b, equal_nan=True)
    both_nan = np.isnan(a) & np.isnan(b)
    with np.errstate(invalid="ignore"):
        close = np.abs(a - b) <= eps * 2.0**-52 * np.maximum(np.abs(a), np.abs(b))
    return bool(np.all(both_nan | (a == b) | close))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", type=int, default=0, help="allowed relative difference, in units of 2^-52")
    eps = parser.parse_args().eps
    rng = np.random.default_rng(7)
    failed = []
    count = 0
    for name in kernels.__all__:
        fn = getattr(kernels, name)
        compiled = njit(fn)
        count += 1
        points = [iter(lambda: 0.3, None)] + [iter(rng.uniform(-1.4, 1.4, 64).tolist()) for _ in range(DRAWS)]
        for values in points:
            plain_args = example_args(fn, values)
            jit_args = [a.copy() if isinstance(a, np.ndarray) else a for a in plain_args]
            with np.errstate(all="ignore"):
                expected = fn(*plain_args)
                got = compiled(*jit_args)
            if not agree(expected, got, eps) or not all(
                agree(p, j, eps) for p, j in zip(plain_args, jit_args, strict=True)
            ):
                failed.append(f"{name} at {[a for a in plain_args if isinstance(a, float)]}")
                break
    how = "bit for bit" if eps == 0 else f"within {eps} x 2^-52 relative"
    print(f"compiled {count} kernels, {len(failed)} differ ({how}, {1 + DRAWS} points each)")
    if failed:
        print("differ:", "\n        ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
