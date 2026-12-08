"""Application entry point."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication

from gotha.ui.i18n import current_language, set_language
from gotha.ui.main_window import MainWindow


def main(argv: Sequence[str] | None = None) -> int:
    app = QApplication(list(sys.argv if argv is None else argv))
    app.setOrganizationName("Gotha")
    app.setApplicationName("Gotha")
    set_language(app, current_language())
    window = MainWindow()
    window.show()
    return app.exec()
