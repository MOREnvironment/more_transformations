"""Sphinx configuration for the more_transformations documentation."""

from importlib.metadata import PackageNotFoundError, version as _version

project = "more_transformations"
author = "Enio Krizman"
copyright = "Enio Krizman"
try:
    release = _version("more_transformations")
except PackageNotFoundError:
    release = "dev"
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "numpydoc",
]

autosummary_generate = True
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

exclude_patterns = ["_build"]
suppress_warnings = ["ref.citation"]  # numpydoc References entries are listed, not cited inline
html_theme = "furo"
html_title = "more_transformations"
