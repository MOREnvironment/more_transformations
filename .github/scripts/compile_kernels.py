"""Compile every kernel with numba.njit and compare it with the plain call, bit for bit.

Run against an installed package:  python compile_kernels.py
"""

import inspect
import sys

import numpy as np
from numba import njit

import more_transformations.kernels as kernels


# a rotation matrix argument ``m`` is passed as its nine row-major entries
ROTATION = tuple(float(x) for x in np.array([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]]).ravel())


def example_args(fn):
    args = []
    for name in inspect.signature(fn).parameters:
        args.append(np.zeros((3, 3)) if name == "out" else ROTATION if name == "m" else 0.3)
    return args


def same(a, b):
    if a is None or b is None:
        return a is b
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def main():
    failed = []
    count = 0
    for name in kernels.__all__:
        fn = getattr(kernels, name)
        plain_args, jit_args = example_args(fn), example_args(fn)
        expected = fn(*plain_args)
        got = njit(fn)(*jit_args)
        count += 1
        if not same(expected, got) or not all(
            same(p, j) for p, j in zip(plain_args, jit_args, strict=True)
        ):
            failed.append(name)
    print(f"compiled {count} kernels, {len(failed)} differ")
    if failed:
        print("differ:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
