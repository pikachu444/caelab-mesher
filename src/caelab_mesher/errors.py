"""Structured errors raised by caelab-mesher.

``PrepError`` keeps its historical name so that callers in other packages
can catch mesher failures without translation. It carries a stable machine
readable ``code``, a human readable ``message`` and JSON-compatible
``details``.
"""
from __future__ import annotations

from typing import Any


class MesherError(Exception):
    """An error that can cross worker, CLI and library boundaries."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = dict(details) if details else {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.code!r}, {self.message!r})"


# Historical name used throughout the extracted modules and by consumers.
PrepError = MesherError

__all__ = ["MesherError", "PrepError"]
