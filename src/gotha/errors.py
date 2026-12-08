"""Errors raised by Gotha core code. The GUI maps each ``code`` to a translated message."""


class GothaError(Exception):
    """A failure with a stable machine-readable ``code`` and an English message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
