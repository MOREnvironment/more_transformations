from more_transformations import angles, linalg, rotations
from more_transformations.angles import Angles
from more_transformations.linalg import LinAlg
from more_transformations.rotations import Rotations


def test_namespace_classes_hold_the_module_functions():
    for module, cls in ((angles, Angles), (rotations, Rotations), (linalg, LinAlg)):
        for name in module.__all__:
            assert getattr(cls, name) is getattr(module, name), name
        assert {n for n in vars(cls) if not n.startswith("__")} == set(module.__all__)


# ---------------------------------------------------------------------------
# NumPy and CasADi layers: the same names, argument names, order and defaults
# ---------------------------------------------------------------------------
MIRRORED = (
    "angles", "rotations", "euler", "quaternion", "ecef", "flat_earth", "frames", "rigid_body",
    "attitude_determination", "geodesic", "utm", "linalg", "pose",
)


NO_GRAPH_FORM = {
    "quaternion": {"mean"},
    "attitude_determination": {"quest", "pose_from_markers"},
    "geodesic": {"decimal_to_dms", "decimal_to_dm"},
    "linalg": {"is_symmetric", "ensure_symmetric", "is_positive_definite", "assert_positive_definite"},
}


SIGNATURE_DIFFERENCES = {
    ("ecef", "ecef_to_llh"): ({"tol": "iterations"}, {"iterations": 4}),
    ("ecef", "ned_to_llh"): ({"tol": "iterations"}, {"iterations": 10}),
    ("ecef", "enu_to_llh"): ({"tol": "iterations"}, {"iterations": 10}),
    ("angles", "circular_mean"): ({"axis": None}, {}),
    ("linalg", "symmetrize"): ({"inplace": None}, {}),
    ("linalg", "safe_inverse"): ({"rcond": None}, {}),
}



def _expected_parameters(module_name, name, numpy_function):
    import inspect

    renamed, defaults = SIGNATURE_DIFFERENCES.get((module_name, name), ({}, {}))
    expected = []
    for p in inspect.signature(numpy_function).parameters.values():
        if p.name in renamed:
            if renamed[p.name] is not None:
                expected.append((renamed[p.name], p.kind, defaults[renamed[p.name]]))
            continue
        expected.append((p.name, p.kind, p.default))
    return expected



def test_casadi_layer_mirrors_the_numpy_layer_except_for_the_allowed_differences():
    import importlib
    import inspect

    used = set()
    for module_name in MIRRORED:
        numpy_module = importlib.import_module(f"more_transformations.{module_name}")
        casadi_module = importlib.import_module(f"more_transformations.casadi.{module_name}")
        twins = [n for n in numpy_module.__all__ if n not in NO_GRAPH_FORM.get(module_name, ())]
        assert sorted(casadi_module.__all__) == sorted(twins), module_name
        for name in NO_GRAPH_FORM.get(module_name, ()):
            assert name in numpy_module.__all__ and name not in casadi_module.__all__, (module_name, name)
        for name in twins:
            actual = [
                (p.name, p.kind, p.default)
                for p in inspect.signature(getattr(casadi_module, name)).parameters.values()
            ]
            assert actual == _expected_parameters(module_name, name, getattr(numpy_module, name)), (module_name, name)
            if (module_name, name) in SIGNATURE_DIFFERENCES:
                used.add((module_name, name))
            assert (getattr(casadi_module, name).__doc__ or "").strip(), (module_name, name)
        class_name = "".join(part.capitalize() for part in module_name.split("_"))
        if module_name in ("ecef", "utm"):
            class_name = module_name.upper()
        if module_name == "linalg":
            class_name = "LinAlg"
        namespace = getattr(casadi_module, class_name)
        for name in casadi_module.__all__:
            assert getattr(namespace, name) is getattr(casadi_module, name), (module_name, name)
    assert used == set(SIGNATURE_DIFFERENCES)



def test_casadi_package_imports_the_real_casadi_and_the_package_import_loads_neither_casadi_nor_numba():
    import subprocess
    import sys

    code = (
        "import sys, more_transformations; assert 'casadi' not in sys.modules and 'numba' not in sys.modules;"
        "import more_transformations.casadi.euler as e; import casadi;"
        "assert e.ca is casadi and hasattr(casadi, 'SX')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)



def test_parameter_tools_declare_their_exports_and_take_options_by_keyword():
    import inspect

    from more_transformations.casadi import parameters

    assert all(hasattr(parameters, n) for n in parameters.__all__)
    for name, option in (("symbols", "kind"), ("check_symmetric_positive_definite", "symmetry_tolerance")):
        assert inspect.signature(getattr(parameters, name)).parameters[option].kind is inspect.Parameter.KEYWORD_ONLY



def test_invalid_shapes_and_types_raise_value_or_type_error_in_both_backends():
    import casadi as ca
    import pytest

    from more_transformations import geodesic, linalg, quaternion, rotations
    from more_transformations.casadi import geodesic as geodesic_ca
    from more_transformations.casadi import linalg as linalg_ca
    from more_transformations.casadi import parameters
    from more_transformations.casadi import quaternion as quaternion_ca
    from more_transformations.casadi import rotations as rotations_ca
    from more_transformations.casadi import utils

    wrong_shape = (
        (rotations_ca.skew, ([1, 2],)), (rotations.skew, ([1, 2],)),
        (linalg_ca.safe_inverse, ([1, 2],)), (linalg.safe_inverse, ([1, 2],)),
        (linalg_ca.symmetrize, ([[1, 2, 3], [4, 5, 6]],)),
        (quaternion_ca.normalize, ([1, 2],)), (quaternion.normalize, ([1, 2],)),
        (quaternion_ca.multiply, ([1, 2, 3, 4], [1, 2])), (quaternion.multiply, ([1, 2, 3, 4], [1, 2])),
        (quaternion_ca.slerp, ([1, 0, 0, 0], [1, 0, 0, 0], [1, 2])),
        (utils.floor_mod, ([1.0, 2.0], [1.0, 2.0, 3.0])),
        (utils.as_matrix, ([[1.0, 2.0], [3.0]],)),
        (rotations_ca.Rx, ([1.0, 2.0],)),
        (parameters.symbols, (["bad"],)),
        (parameters.check_symmetric_positive_definite, ({}, "M")),
        (parameters.check_symmetric_positive_definite, ([1, 2], "M")),
    )
    for function, args in wrong_shape:
        with pytest.raises((ValueError, TypeError)):
            function(*args)
    for function in (rotations_ca.skew, linalg_ca.safe_inverse, quaternion_ca.normalize, quaternion.normalize, rotations_ca.Rx):
        with pytest.raises(TypeError):
            function(object())
    with pytest.raises(ValueError):
        parameters.check_values((), {"x": 1.0})  # a name that is not declared
    with pytest.raises(TypeError):
        parameters.check_values(("x",), {})
    with pytest.raises(TypeError):
        parameters.freeze(object(), (), {})
    # symbolic arguments are checked for their shape too
    with pytest.raises(ValueError):
        rotations_ca.skew(ca.SX.sym("v", 2))
    with pytest.raises(ValueError):
        quaternion_ca.normalize(ca.MX.sym("q", 3))
    assert geodesic_ca.dms_to_decimal(1, 30, 0) == 1.5 and geodesic.dms_to_decimal(1, 30, 0) == 1.5


def test_public_docstrings_do_not_advertise_runtime_errors():
    import importlib
    import inspect

    for name in ("angles", "attitude_determination", "ecef", "euler", "flat_earth", "frames", "geodesic", "linalg",
                 "parameters", "quaternion", "rigid_body", "rotations", "utils", "utm"):
        module = importlib.import_module(f"more_transformations.casadi.{name}")
        for public in module.__all__:
            doc = inspect.getdoc(getattr(module, public)) or ""
            assert "RuntimeError" not in doc, (name, public)


def test_parameter_flags_and_metadata_are_keyword_only_and_the_gimbal_tolerance_is_private():
    import inspect

    import pytest

    from more_transformations.casadi.parameters import Parameter
    from more_transformations.kernels import euler as kernel_euler

    parameters = inspect.signature(Parameter).parameters
    assert list(parameters)[:6] == ["name", "shape", "unit", "meaning", "minimum", "maximum"]
    assert all(parameters[n].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for n in list(parameters)[:6])
    for option in ("minimum_exclusive", "maximum_exclusive", "source_kind"):
        assert parameters[option].kind is inspect.Parameter.KEYWORD_ONLY
    assert Parameter("x", (1, 1), "m", "a length", 0.0, 1.0, maximum_exclusive=True).maximum_exclusive
    with pytest.raises(TypeError):
        Parameter("x", (1, 1), "m", "a length", 0.0, 1.0, False, True)
    assert not hasattr(kernel_euler, "GIMBAL_TOL") and kernel_euler._GIMBAL_TOL > 0.0
