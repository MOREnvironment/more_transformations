# Contributing

## Tests

```bash
pip install -e ".[dev]"
pytest
```

## Documentation

```bash
pip install -e ".[docs]"
python -m sphinx -b html -W docs docs/_build/html
python -m sphinx -b doctest docs docs/_build/doctest
```

## Style

```bash
ruff check .
ruff format .
mypy
```

## Rules

- Every public function has a numpydoc docstring: summary, Parameters (units and shapes), Returns, Raises, References.
- A function that implements a published equation cites it in a References section, with the equation and page numbers, and a CasADi function carries the References of its NumPy twin. A function that only renames, reorders, converts a format or checks a property has no References section.
- One name per operation, the same in the numpy and the CasADi layer.
- Every numpy function has a CasADi twin, except for the differences listed in the documentation.
- After 1.0, changes are additive only; a rename or a removal needs a new major version.
