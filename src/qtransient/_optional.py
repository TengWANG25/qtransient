"""Qiskit is optional. Only code that builds or runs a circuit asks for it."""

from __future__ import annotations


def require_qiskit(what: str) -> None:
    """Raise an ImportError that says how to install Qiskit if it is missing."""
    try:
        import qiskit  # noqa: F401
    except ImportError as exc:
        raise ImportError(f'{what} requires Qiskit. Install it with pip install "qiskit>=2.0".') from exc
