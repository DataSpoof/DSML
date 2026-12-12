"""MLPilot integration for DSML.

MLPilot runs a project described by ``mlpilot.yaml`` on an interchangeable backend:

* ``RustBackend``    – DSML (in-process via ``dsml_native`` when installed, otherwise the ``dsml`` CLI)
* ``SklearnBackend`` – scikit-learn (optional dependency, imported lazily)

Both implement :class:`MLBackend`, so switching engines is a one-line config change::

    backend: dsml      # or: sklearn
"""

from .backends import MLBackend, RustBackend, SklearnBackend, get_backend
from .config import MLPilotConfig, parse_yaml
from .pilot import run_project

__all__ = [
    "MLBackend",
    "RustBackend",
    "SklearnBackend",
    "get_backend",
    "MLPilotConfig",
    "parse_yaml",
    "run_project",
]
__version__ = "0.1.0"
