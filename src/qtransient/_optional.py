"""Qiskit and NWQLib are optional. Only code that needs one of them asks for it."""

from __future__ import annotations


def require_qiskit(what: str) -> None:
    """Raise an ImportError that says how to install Qiskit if it is missing."""
    try:
        import qiskit  # noqa: F401
    except ImportError as exc:
        raise ImportError(f'{what} requires Qiskit. Install it with pip install "qiskit>=2.0".') from exc


def require_nwqlib() -> None:
    """Raise an ImportError that says how to install NWQLib if it is missing."""
    try:
        import nwqlib  # noqa: F401
    except ImportError as exc:
        raise ImportError('QSVTSolver requires NWQLib and Python 3.12 or later. '
                          'Install it with pip install "nwqlib[aer]>=1.0.6,<1.1".') from exc
